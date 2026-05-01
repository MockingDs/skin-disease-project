// MainActivity.java — with adaptive fusion + CAM heatmap + XAI explanation
package com.example.skindisease;

import android.Manifest;
import android.animation.ArgbEvaluator;
import android.animation.ValueAnimator;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.provider.MediaStore;
import android.util.Log;
import android.view.View;
import android.view.animation.AnimationUtils;
import android.widget.*;
import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;
import androidx.gridlayout.widget.GridLayout;

import com.google.android.material.button.MaterialButton;
import com.google.android.material.card.MaterialCardView;
import com.google.android.material.checkbox.MaterialCheckBox;
import com.google.android.material.progressindicator.LinearProgressIndicator;
import com.google.android.material.textfield.TextInputEditText;
import org.json.JSONObject;
import org.pytorch.IValue;
import org.pytorch.Module;
import org.pytorch.Tensor;
import org.pytorch.torchvision.TensorImageUtils;

import com.facebook.soloader.SoLoader;

import java.io.*;
import java.util.*;

public class MainActivity extends AppCompatActivity {

    // ─── Request codes ───────────────────────────────────────────
    private static final int CAMERA_REQUEST     = 100;
    private static final int GALLERY_REQUEST    = 200;
    private static final int PERMISSION_REQUEST = 300;

    // ─── Views ───────────────────────────────────────────────────
    private ImageView imageView;
    private ImageView camOverlayView;       // NEW: GradCAM heatmap overlay
    private TextView  resultText;
    private TextView  xaiExplanationText;   // NEW: XAI explanation
    private TextView  fusionInfoText;       // NEW: shows how fusion was done
    private MaterialCardView resultCard;
    private MaterialCardView camCard;       // NEW: card wrapping heatmap + explanation
    private FrameLayout      loadingOverlay;
    private LinearLayout     confidenceContainer;
    private TextView         titleText;

    // ─── Models ──────────────────────────────────────────────────
    private Module imageModule;     // skin_model_android.pt  (logits only, fast)
    private Module camModule;       // skin_cam_android.pt    (logits + 7×7 CAM)
    private Module skinModule;      // skin_binary.pt         (skin/non-skin check)
    private Module textModule;      // text_mobile.pt

    // ─── State ───────────────────────────────────────────────────
    private Bitmap   bitmap;
    private HashMap<String, Integer> vocab          = new HashMap<>();
    private HashMap<String, String>  symptomSeverityMap = new HashMap<>();
    private ArrayList<MaterialCheckBox> checkBoxList = new ArrayList<>();

    // ─── UI widgets ──────────────────────────────────────────────
    private GridLayout        symptomContainer;
    private MaterialCheckBox  cbNoSymptoms;
    private TextInputEditText etOtherSymptoms;
    private RadioGroup        locationGroup, lesionGroup, patternGroup, progressionGroup;

    // ─── Constants ───────────────────────────────────────────────
    private static final String[] CLASSES = {
            "Atopic Dermatitis", "Eczema", "Fungal Infection", "Healthy",
            "Psoriasis", "Seborrheic Keratoses", "Viral Infection"
    };

    private static final String[] SYMPTOMS = {
            "itching", "redness", "burning", "pain", "scaling",
            "swelling", "blisters", "dry", "crusting"
    };

    // Disease-specific XAI explanations (used for natural language output)
    private static final Map<String, String> DISEASE_PATTERN = new HashMap<String, String>() {{
        put("Atopic Dermatitis",
                "The model detected inflamed, itchy skin patches with diffuse redness. " +
                        "Atopic Dermatitis typically appears in skin folds (elbows, knees, neck) " +
                        "and is characterised by dry, scaly, intensely itchy lesions.");
        put("Eczema",
                "The model identified areas of red, inflamed skin with possible weeping or " +
                        "crusting. Eczema presents as patches of dry, itchy skin that may crack, " +
                        "blister or become thickened over time.");
        put("Fungal Infection",
                "The model detected a ring-like or scaling lesion pattern consistent with " +
                        "fungal infection. Dermatomycoses typically show well-defined, annular " +
                        "(ring-shaped) borders with central clearing.");
        put("Healthy",
                "No significant lesion pattern was detected. The skin appears within normal " +
                        "range. If you have concerns, consult a dermatologist for a clinical evaluation.");
        put("Psoriasis",
                "The model identified thick, silvery-scaled plaques on a red background. " +
                        "Psoriasis typically appears on extensor surfaces (elbows, knees, scalp) " +
                        "with sharply demarcated, well-defined borders.");
        put("Seborrheic Keratoses",
                "The model detected a raised, waxy or wart-like growth with a stuck-on " +
                        "appearance. Seborrheic Keratoses are benign, common in older adults, and " +
                        "range in colour from light tan to dark brown.");
        put("Viral Infection",
                "The model identified clustered blisters, warts or pox-like lesions " +
                        "consistent with a viral skin infection. Common types include warts (HPV), " +
                        "molluscum contagiosum, or herpes simplex.");
    }};

    // ═════════════════════════════════════════════════════════════
    // onCreate
    // ═════════════════════════════════════════════════════════════

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        initViews();
        setupAnimations();
        generateSymptoms();
        checkPermissions();
        loadModels();
    }

    // ═════════════════════════════════════════════════════════════
    // View initialisation
    // ═════════════════════════════════════════════════════════════

    private void initViews() {
        locationGroup    = findViewById(R.id.locationGroup);
        lesionGroup      = findViewById(R.id.lesionGroup);
        patternGroup     = findViewById(R.id.patternGroup);
        progressionGroup = findViewById(R.id.progressionGroup);
        imageView        = findViewById(R.id.imageView);
        resultText       = findViewById(R.id.resultText);
        resultCard       = findViewById(R.id.resultCard);
        loadingOverlay   = findViewById(R.id.loadingOverlay);
        confidenceContainer = findViewById(R.id.confidenceContainer);
        titleText        = findViewById(R.id.titleText);
        symptomContainer = findViewById(R.id.symptomContainer);
        cbNoSymptoms     = findViewById(R.id.cbNoSymptoms);
        etOtherSymptoms  = findViewById(R.id.etOtherSymptoms);

        // NEW views — add these to your activity_main.xml (see comments below)
        camOverlayView    = findViewById(R.id.camOverlayView);
        xaiExplanationText = findViewById(R.id.xaiExplanationText);
        fusionInfoText    = findViewById(R.id.fusionInfoText);
        camCard           = findViewById(R.id.camCard);

        MaterialButton btnCamera  = findViewById(R.id.btnCamera);
        MaterialButton btnGallery = findViewById(R.id.btnGallery);
        MaterialButton btnPredict = findViewById(R.id.btnPredict);

        btnCamera.setOnClickListener(v -> openCamera());
        btnGallery.setOnClickListener(v -> openGallery());
        btnPredict.setOnClickListener(v -> predictWithAnimation());

        cbNoSymptoms.setOnCheckedChangeListener((buttonView, isChecked) -> {
            for (MaterialCheckBox cb : checkBoxList) {
                cb.setEnabled(!isChecked);
                if (isChecked) cb.setChecked(false);
            }
            if (isChecked) symptomSeverityMap.clear();
        });
    }

    private void setupAnimations() {
        GradientDrawable gradient = new GradientDrawable();
        gradient.setShape(GradientDrawable.RECTANGLE);
        gradient.setColors(new int[]{
                getColor(R.color.background_gradient_start),
                getColor(R.color.background_gradient_mid),
                getColor(R.color.background_gradient_end)
        });
        gradient.setGradientType(GradientDrawable.LINEAR_GRADIENT);
        gradient.setOrientation(GradientDrawable.Orientation.TL_BR);
        View bgView = findViewById(R.id.gradientBackground);
        bgView.setBackground(gradient);
        titleText.startAnimation(AnimationUtils.loadAnimation(this, R.anim.slide_up));
    }

    // ═════════════════════════════════════════════════════════════
    // Symptom grid generation
    // ═════════════════════════════════════════════════════════════

    private void generateSymptoms() {
        symptomContainer.removeAllViews();
        checkBoxList.clear();

        for (String symptom : SYMPTOMS) {
            LinearLayout container = new LinearLayout(this);
            container.setOrientation(LinearLayout.VERTICAL);

            GridLayout.LayoutParams params = new GridLayout.LayoutParams();
            params.width = GridLayout.LayoutParams.MATCH_PARENT;
            params.setMargins(8, 12, 8, 12);
            container.setLayoutParams(params);

            MaterialCheckBox checkBox = new MaterialCheckBox(this);
            checkBox.setText(symptom);
            checkBox.setTextColor(getColor(R.color.white));
            checkBox.setTextSize(15);

            RadioGroup severityGroup = new RadioGroup(this);
            severityGroup.setOrientation(RadioGroup.HORIZONTAL);
            severityGroup.setVisibility(View.GONE);

            for (String level : new String[]{"slight", "mid", "severe"}) {
                RadioButton rb = new RadioButton(this);
                rb.setText(level);
                rb.setTextColor(getColor(R.color.white));
                severityGroup.addView(rb);
            }

            checkBox.setOnCheckedChangeListener((btn, isChecked) -> {
                severityGroup.setVisibility(isChecked ? View.VISIBLE : View.GONE);
                if (!isChecked) {
                    symptomSeverityMap.remove(symptom.toLowerCase());
                    severityGroup.clearCheck();
                }
            });

            severityGroup.setOnCheckedChangeListener((group, checkedId) -> {
                RadioButton selected = group.findViewById(checkedId);
                if (selected != null) {
                    symptomSeverityMap.put(
                            symptom.toLowerCase().replace(" ", ""),
                            selected.getText().toString().toLowerCase());
                }
            });

            TextView label = new TextView(this);
            label.setText("Select severity:");
            label.setTextColor(getColor(R.color.white_70));
            label.setTextSize(12);

            container.addView(checkBox);
            container.addView(label);
            container.addView(severityGroup);
            symptomContainer.addView(container);
            checkBoxList.add(checkBox);
        }
    }

    // ═════════════════════════════════════════════════════════════
    // Permissions / Camera / Gallery
    // ═════════════════════════════════════════════════════════════

    private void checkPermissions() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M &&
                ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                        != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this,
                    new String[]{Manifest.permission.CAMERA}, PERMISSION_REQUEST);
        }
    }

    private void openCamera() {
        Intent intent = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
        if (intent.resolveActivity(getPackageManager()) != null)
            startActivityForResult(intent, CAMERA_REQUEST);
    }

    private void openGallery() {
        startActivityForResult(
                new Intent(Intent.ACTION_PICK, MediaStore.Images.Media.EXTERNAL_CONTENT_URI),
                GALLERY_REQUEST);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        try {
            if (requestCode == CAMERA_REQUEST && resultCode == RESULT_OK && data != null) {
                bitmap = (Bitmap) data.getExtras().get("data");
            } else if (requestCode == GALLERY_REQUEST && resultCode == RESULT_OK && data != null) {
                bitmap = MediaStore.Images.Media.getBitmap(getContentResolver(), data.getData());
            }
            if (bitmap != null) {
                imageView.setImageBitmap(bitmap);
                imageView.startAnimation(AnimationUtils.loadAnimation(this, R.anim.fade_in));
                // Hide previous results when new image is selected
                resultCard.setVisibility(View.GONE);
                camCard.setVisibility(View.GONE);
            }
        } catch (Exception e) {
            Toast.makeText(this, "Error loading image", Toast.LENGTH_SHORT).show();
        }
    }

    // ═════════════════════════════════════════════════════════════
    // Model loading
    // ═════════════════════════════════════════════════════════════

    private void loadModels() {
        try {
            SoLoader.init(this, false);
            skinModule  = Module.load(assetFilePath(this, "skin_binary.pt"));
            imageModule = Module.load(assetFilePath(this, "skin_model_android.pt"));
            camModule   = Module.load(assetFilePath(this, "skin_cam_android.pt"));
            textModule  = Module.load(assetFilePath(this, "text_mobile.pt"));
            loadVocab();
            Toast.makeText(this, "Models loaded ✓", Toast.LENGTH_SHORT).show();
        } catch (Exception e) {
            Log.e("MODEL_ERROR", "Loading failed", e);
            resultText.setText("Model load error: " + e.getMessage());
        }
    }

    private void loadVocab() {
        try {
            InputStream is = getAssets().open("vocab.json");
            BufferedReader reader = new BufferedReader(new InputStreamReader(is));
            StringBuilder builder = new StringBuilder();
            String line;
            while ((line = reader.readLine()) != null) builder.append(line);
            JSONObject json = new JSONObject(builder.toString());
            Iterator<String> keys = json.keys();
            while (keys.hasNext()) {
                String k = keys.next();
                vocab.put(k, json.getInt(k));
            }
        } catch (Exception e) { e.printStackTrace(); }
    }

    // ═════════════════════════════════════════════════════════════
    // Skin detector (binary)
    // ═════════════════════════════════════════════════════════════

    private boolean isSkinML(Bitmap bmp) {
        Bitmap resized = Bitmap.createScaledBitmap(bmp, 224, 224, true);
        Tensor input   = TensorImageUtils.bitmapToFloat32Tensor(resized,
                TensorImageUtils.TORCHVISION_NORM_MEAN_RGB,
                TensorImageUtils.TORCHVISION_NORM_STD_RGB);
        float[] scores = skinModule.forward(IValue.from(input)).toTensor().getDataAsFloatArray();
        float exp0 = (float) Math.exp(scores[0]);
        float exp1 = (float) Math.exp(scores[1]);
        float skinProb = exp1 / (exp0 + exp1);
        Log.d("SKIN_CHECK", "skinProb=" + skinProb);
        return skinProb > 0.5f;
    }

    // ═════════════════════════════════════════════════════════════
    // Prediction entry point
    // ═════════════════════════════════════════════════════════════

    private void predictWithAnimation() {
        resultCard.setVisibility(View.GONE);
        camCard.setVisibility(View.GONE);
        confidenceContainer.removeAllViews();

        if (bitmap == null)           { animateError("Please select an image first"); return; }
        if (imageModule == null)      { animateError("Models not loaded properly");   return; }

        loadingOverlay.setVisibility(View.VISIBLE);
        new Handler().postDelayed(() -> {
            try { performPrediction(); }
            catch (Exception e) {
                loadingOverlay.setVisibility(View.GONE);
                animateError("Prediction error: " + e.getMessage());
                Log.e("PREDICT", "error", e);
            }
        }, 400);
    }

    // ═════════════════════════════════════════════════════════════
    // Core prediction + CAM
    // ═════════════════════════════════════════════════════════════

    private void performPrediction() {
        // 1. Skin check
        if (!isSkinML(bitmap)) {
            loadingOverlay.setVisibility(View.GONE);
            resultCard.setVisibility(View.VISIBLE);
            resultText.setText("⚠️  Please upload a clear skin image.");
            confidenceContainer.setVisibility(View.GONE);
            camCard.setVisibility(View.GONE);
            return;
        }

        Bitmap resized224 = Bitmap.createScaledBitmap(bitmap, 224, 224, true);
        Tensor imageTensor = TensorImageUtils.bitmapToFloat32Tensor(
                resized224,
                TensorImageUtils.TORCHVISION_NORM_MEAN_RGB,
                TensorImageUtils.TORCHVISION_NORM_STD_RGB);

        // 2. CAM model (returns logits + 7×7 cam map)
        IValue[] camOutputs = camModule.forward(IValue.from(imageTensor)).toTuple();
        float[]  imageLogits = camOutputs[0].toTensor().getDataAsFloatArray();
        float[]  camData     = camOutputs[1].toTensor().getDataAsFloatArray(); // length 49

        // 3. Text model
        Tensor textTensor = textModule
                .forward(IValue.from(getTextTensor()))
                .toTensor();

        float[] textLogits = textTensor.getDataAsFloatArray();

        // ── Adaptive fusion ───────────────────────────────────────
        float[] imageProbs = softmax(imageLogits);
        float[] textProbs  = softmax(textLogits);

        boolean hasTextInput  = !symptomSeverityMap.isEmpty() || hasRadioSelection();
        float[] finalProbs;
        String  fusionNote;

        if (!hasTextInput) {
            // No symptoms filled → image only
            finalProbs = imageProbs;
            fusionNote = "Image only (no symptoms entered)";
        } else {
            // Compute image entropy: high entropy = uncertain model
            float imageEntropy   = entropy(imageProbs);
            float maxEntropy     = (float)(Math.log(CLASSES.length) / Math.log(2));
            float imageUncertain = imageEntropy / maxEntropy;  // 0=certain, 1=random

            int imagePred  = argmax(imageProbs);
            int textPred   = argmax(textProbs);
            float textConf = textProbs[textPred];

            float imgW, txtW;

            if (imagePred == textPred) {
                // Agreement → trust image more but acknowledge text
                imgW = 0.65f;
                txtW = 0.35f;
                fusionNote = String.format(
                        "Image (%.0f%%) + Symptoms (%.0f%%) — both agree on %s",
                        imgW*100, txtW*100, CLASSES[imagePred]);
            } else if (textConf > 0.55f && imageUncertain > 0.45f) {
                // Text is confident + image is uncertain → give text more power
                imgW = 0.40f;
                txtW = 0.60f;
                fusionNote = String.format(
                        "⚖️ Symptoms overrode image (img uncertain=%.0f%%). " +
                                "Image→%s, Symptoms→%s",
                        imageUncertain*100, CLASSES[imagePred], CLASSES[textPred]);
            } else if (textConf > 0.65f) {
                // Text very confident even though image is confident too
                imgW = 0.50f;
                txtW = 0.50f;
                fusionNote = String.format(
                        "⚖️ Equal weight — strong symptom signal for %s " +
                                "vs image signal for %s",
                        CLASSES[textPred], CLASSES[imagePred]);
            } else {
                // Image is more reliable, symptoms provide mild support
                imgW = 0.70f - (imageUncertain * 0.15f);   // 0.55–0.70
                txtW = 1.0f - imgW;
                fusionNote = String.format(
                        "Image (%.0f%%) + Symptoms (%.0f%%)",
                        imgW*100, txtW*100);
            }

            finalProbs = new float[CLASSES.length];
            for (int i = 0; i < CLASSES.length; i++) {
                finalProbs[i] = imgW * imageProbs[i] + txtW * textProbs[i];
            }

            // Re-normalise (weighted sum of softmaxes is not guaranteed to sum to 1)
            float sum = 0;
            for (float p : finalProbs) sum += p;
            for (int i = 0; i < finalProbs.length; i++) finalProbs[i] /= sum;
        }

        // 4. Build heatmap overlay bitmap
        Bitmap heatmapBitmap = buildHeatmapOverlay(resized224, camData);

        // 5. Display
        loadingOverlay.setVisibility(View.GONE);
        displayResults(finalProbs, fusionNote, heatmapBitmap);
    }

    // ═════════════════════════════════════════════════════════════
    // Build GradCAM / CAM heatmap overlay
    // ═════════════════════════════════════════════════════════════

    private Bitmap buildHeatmapOverlay(Bitmap original, float[] camData7x7) {
        // camData7x7 is a flat float[49] in row-major order (7×7)
        final int CAM_SIZE = 7;
        final int OUT_SIZE = 224;

        // Bilinear upsample 7×7 → 224×224
        float[] upsampled = bilinearUpsample(camData7x7, CAM_SIZE, CAM_SIZE, OUT_SIZE, OUT_SIZE);

        // Convert to ARGB bitmap with JET colormap, 50 % alpha
        Bitmap heatmap = Bitmap.createBitmap(OUT_SIZE, OUT_SIZE, Bitmap.Config.ARGB_8888);
        for (int y = 0; y < OUT_SIZE; y++) {
            for (int x = 0; x < OUT_SIZE; x++) {
                float v   = upsampled[y * OUT_SIZE + x];   // already 0–1
                int   rgb = jetColormap(v);
                int   a   = (int)(v * 180);                // more transparent where no activation
                heatmap.setPixel(x, y, Color.argb(a,
                        Color.red(rgb), Color.green(rgb), Color.blue(rgb)));
            }
        }

        // Blend heatmap over original
        Bitmap result = original.copy(Bitmap.Config.ARGB_8888, true);
        Canvas canvas = new Canvas(result);
        canvas.drawBitmap(heatmap, 0, 0, null);
        return result;
    }

    /** Bilinear interpolation for upsampling a flat float array */
    private float[] bilinearUpsample(float[] src, int sw, int sh, int dw, int dh) {
        float[] dst = new float[dw * dh];
        float xScale = (float)(sw - 1) / (dw - 1);
        float yScale = (float)(sh - 1) / (dh - 1);
        for (int dy = 0; dy < dh; dy++) {
            for (int dx = 0; dx < dw; dx++) {
                float sx = dx * xScale;
                float sy = dy * yScale;
                int x0 = (int) sx,  x1 = Math.min(x0 + 1, sw - 1);
                int y0 = (int) sy,  y1 = Math.min(y0 + 1, sh - 1);
                float wx = sx - x0, wy = sy - y0;
                float v = (1-wx)*(1-wy)*src[y0*sw+x0]
                        +    wx *(1-wy)*src[y0*sw+x1]
                        + (1-wx)*   wy *src[y1*sw+x0]
                        +    wx *   wy *src[y1*sw+x1];
                dst[dy * dw + dx] = v;
            }
        }
        return dst;
    }

    /**
     * JET colormap: 0→blue, 0.5→green, 1→red
     * Same colormap used in OpenCV / matplotlib for heatmaps
     */
    private int jetColormap(float v) {
        v = Math.max(0f, Math.min(1f, v));
        float r, g, b;
        if (v < 0.25f) {
            r = 0; g = 4*v; b = 1;
        } else if (v < 0.5f) {
            r = 0; g = 1; b = 1 - 4*(v - 0.25f);
        } else if (v < 0.75f) {
            r = 4*(v - 0.5f); g = 1; b = 0;
        } else {
            r = 1; g = 1 - 4*(v - 0.75f); b = 0;
        }
        return Color.rgb((int)(r*255), (int)(g*255), (int)(b*255));
    }

    // ═════════════════════════════════════════════════════════════
    // Display results + heatmap + XAI
    // ═════════════════════════════════════════════════════════════

    private void displayResults(float[] probs, String fusionNote, Bitmap heatmap) {

        // ── Top-3 sorted ─────────────────────────────────────────
        float[] copy = probs.clone();
        int[] topIdx = new int[3];
        for (int i = 0; i < 3; i++) {
            int best = 0;
            for (int j = 1; j < copy.length; j++) if (copy[j] > copy[best]) best = j;
            topIdx[i] = best;
            copy[best] = -1;
        }

        // ── Result text ───────────────────────────────────────────
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < topIdx.length; i++) {
            int idx = topIdx[i];
            sb.append(i == 0 ? "🏆 " : "   ")
                    .append(i + 1).append(". ").append(CLASSES[idx])
                    .append("  (").append(String.format("%.1f", probs[idx]*100)).append("%)\n");
        }
        resultText.setText(sb.toString());

        // ── Fusion info ───────────────────────────────────────────
        fusionInfoText.setText("ℹ️ " + fusionNote);
        fusionInfoText.setVisibility(View.VISIBLE);

        // ── Confidence bars ───────────────────────────────────────
        confidenceContainer.removeAllViews();
        confidenceContainer.setVisibility(View.VISIBLE);
        for (int i = 0; i < 3; i++) {
            int idx = topIdx[i];
            View barView = getLayoutInflater().inflate(R.layout.item_confidence_bar, null);
            ((TextView) barView.findViewById(R.id.confidenceLabel)).setText(CLASSES[idx]);
            ((LinearProgressIndicator) barView.findViewById(R.id.confidenceProgress))
                    .setProgress((int)(probs[idx]*100));
            ((TextView) barView.findViewById(R.id.confidencePercent))
                    .setText(String.format("%.1f%%", probs[idx]*100));
            confidenceContainer.addView(barView);

            // Staggered fade-in
            barView.setAlpha(0f);
            barView.animate().alpha(1f).setDuration(300).setStartDelay(i * 100).start();
        }

        resultCard.setVisibility(View.VISIBLE);
        resultCard.startAnimation(AnimationUtils.loadAnimation(this, R.anim.slide_up));

        // ── GradCAM heatmap ───────────────────────────────────────
        if (heatmap != null) {
            camOverlayView.setImageBitmap(heatmap);
            camCard.setVisibility(View.VISIBLE);
            camCard.startAnimation(AnimationUtils.loadAnimation(this, R.anim.slide_up));
        }

        // ── XAI explanation ───────────────────────────────────────
        String topDisease = CLASSES[topIdx[0]];
        float  topConf    = probs[topIdx[0]];
        String explanation = buildXaiExplanation(topDisease, topConf, probs, topIdx);
        xaiExplanationText.setText(explanation);
        xaiExplanationText.setVisibility(View.VISIBLE);
    }

    // ═════════════════════════════════════════════════════════════
    // XAI natural-language explanation builder
    // ═════════════════════════════════════════════════════════════

    /**
     * Builds a plain-English explanation of the prediction combining:
     *   - What visual features the CAM highlighted
     *   - How confident the model is
     *   - Why symptoms support or contradict the prediction
     *   - A disease-specific clinical description
     *   - A disclaimer
     */
    private String buildXaiExplanation(String topDisease, float topConf,
                                       float[] probs, int[] topIdx) {
        StringBuilder xai = new StringBuilder();

        // ── Confidence narrative ──────────────────────────────────
        xai.append("📊 Model Confidence Analysis\n");
        if (topConf > 0.75f) {
            xai.append("The model is highly confident (").append(f1(topConf*100))
                    .append("%) in this prediction. The visual features are strong and distinct.\n\n");
        } else if (topConf > 0.50f) {
            xai.append("The model has moderate confidence (").append(f1(topConf*100))
                    .append("%). Consider reviewing the top-2 result as well.\n\n");
        } else {
            xai.append("The model is uncertain (").append(f1(topConf*100))
                    .append("%). Multiple diseases share similar visual features. " +
                            "Symptom selection is especially important here.\n\n");
        }

        // ── Visual explanation (CAM) ──────────────────────────────
        xai.append("🔍 What the AI Looked At (GradCAM)\n");
        xai.append("The heatmap above shows which regions influenced the prediction. ");
        xai.append("Red/yellow areas = high importance. Blue areas = ignored by the model. ");
        xai.append("If the red region aligns with the lesion (not the background), ");
        xai.append("the model is correctly focused on the skin condition.\n\n");

        // ── Symptom agreement ─────────────────────────────────────
        xai.append("💊 Symptom Analysis\n");
        if (symptomSeverityMap.isEmpty() && !hasRadioSelection()) {
            xai.append("No symptoms were entered. The prediction is based on image alone. " +
                    "Adding symptoms can significantly improve accuracy.\n\n");
        } else {
            xai.append("Entered symptoms: ");
            if (!symptomSeverityMap.isEmpty()) {
                for (Map.Entry<String, String> entry : symptomSeverityMap.entrySet()) {
                    xai.append(entry.getKey()).append(" (").append(entry.getValue()).append("), ");
                }
                // Remove trailing comma
                if (xai.toString().endsWith(", ")) {
                    xai.setLength(xai.length() - 2);
                }
            } else {
                xai.append("location/lesion/pattern/progression selected");
            }
            xai.append(".\n");
            xai.append("These were combined with the image analysis using adaptive weighting.\n\n");
        }

        // ── Differential note ─────────────────────────────────────
        float secondConf = probs[topIdx[1]];
        if (secondConf > 0.20f) {
            xai.append("⚠️ Differential Diagnosis\n");
            xai.append(CLASSES[topIdx[1]]).append(" (").append(f1(secondConf*100))
                    .append("%) also scored significantly. These two conditions can have ");
            xai.append("overlapping presentations. A dermatologist examination is advised.\n\n");
        }

        // ── Disease-specific explanation ──────────────────────────
        xai.append("📋 About ").append(topDisease).append("\n");
        String diseaseInfo = DISEASE_PATTERN.get(topDisease);
        xai.append(diseaseInfo != null ? diseaseInfo :
                "No specific description available for this condition.");
        xai.append("\n\n");

        // ── Disclaimer ────────────────────────────────────────────
        xai.append("⚕️ Disclaimer\n");
        xai.append("This is an AI-assisted screening tool and NOT a medical diagnosis. " +
                "Always consult a qualified dermatologist for clinical evaluation and treatment.");

        return xai.toString();
    }

    private String f1(float v) { return String.format("%.1f", v); }

    // ═════════════════════════════════════════════════════════════
    // Text feature tensor (27-dim, same as training)
    // ═════════════════════════════════════════════════════════════

    private Tensor getTextTensor() {
        float[] features = new float[27];

        for (String symptom : symptomSeverityMap.keySet()) {
            switch (symptom) {
                case "itching":  features[0]  = 1; break;
                case "redness":  features[1]  = 1; break;
                case "scaling":  features[2]  = 1; break;
                case "blisters": features[3]  = 1; break;
                case "dry":      features[4]  = 1; break;
                case "crusting": features[24] = 1; break;
            }
            String severity = symptomSeverityMap.get(symptom);
            if (severity != null) {
                switch (severity) {
                    case "slight": features[25] = Math.max(features[25], 0.3f); break;
                    case "mid":    features[25] = Math.max(features[25], 0.6f); break;
                    case "severe": features[25] = Math.max(features[25], 1.0f); break;
                }
            }
        }

        int lesionId = lesionGroup.getCheckedRadioButtonId();
        if (lesionId != -1) {
            String t = ((RadioButton)findViewById(lesionId)).getText().toString().toLowerCase();
            if (t.equals("patch"))  features[5] = 1;
            if (t.equals("plaque")) features[6] = 1;
            if (t.equals("bump"))   features[7] = 1;
            if (t.equals("growth")) features[8] = 1;
        }

        int locId = locationGroup.getCheckedRadioButtonId();
        if (locId != -1) {
            String t = ((RadioButton)findViewById(locId)).getText().toString().toLowerCase();
            if (t.equals("flexural")) features[9]  = 1;
            if (t.equals("extensor")) features[10] = 1;
            if (t.equals("folds"))    features[11] = 1;
        }

        int patternId = patternGroup.getCheckedRadioButtonId();
        if (patternId != -1) {
            String t = ((RadioButton)findViewById(patternId)).getText().toString().toLowerCase();
            if (t.equals("ring"))    features[16] = 1;
            if (t.equals("sharp"))   features[14] = 1;
            if (t.equals("blurry"))  features[15] = 1;
            if (t.equals("cluster")) features[20] = 1;
        }

        int progId = progressionGroup.getCheckedRadioButtonId();
        if (progId != -1) {
            String t = ((RadioButton)findViewById(progId)).getText().toString().toLowerCase();
            if (t.equals("chronic"))   features[17] = 1;
            if (t.equals("trigger"))   features[18] = 1;
            if (t.equals("spreading")) features[19] = 1;
        }

        features[26] = 0.5f;
        return Tensor.fromBlob(features, new long[]{1, 27});
    }

    // ═════════════════════════════════════════════════════════════
    // Math helpers
    // ═════════════════════════════════════════════════════════════

    private float[] softmax(float[] input) {
        float max = input[0];
        for (float v : input) if (v > max) max = v;   // numerical stability
        float sum = 0;
        float[] exp = new float[input.length];
        for (int i = 0; i < input.length; i++) {
            exp[i] = (float) Math.exp(input[i] - max);
            sum += exp[i];
        }
        for (int i = 0; i < exp.length; i++) exp[i] /= sum;
        return exp;
    }

    /** Shannon entropy in bits */
    private float entropy(float[] probs) {
        float h = 0;
        for (float p : probs) if (p > 1e-9f) h -= p * (float)(Math.log(p) / Math.log(2));
        return h;
    }

    private int argmax(float[] arr) {
        int best = 0;
        for (int i = 1; i < arr.length; i++) if (arr[i] > arr[best]) best = i;
        return best;
    }

    private boolean hasRadioSelection() {
        return locationGroup.getCheckedRadioButtonId() != -1
                || lesionGroup.getCheckedRadioButtonId() != -1
                || patternGroup.getCheckedRadioButtonId() != -1
                || progressionGroup.getCheckedRadioButtonId() != -1;
    }

    // ═════════════════════════════════════════════════════════════
    // Error animation
    // ═════════════════════════════════════════════════════════════

    private void animateError(String message) {
        resultText.setText(message);
        resultCard.setVisibility(View.VISIBLE);
        resultCard.startAnimation(AnimationUtils.loadAnimation(this, R.anim.fade_in));
        ValueAnimator anim = ValueAnimator.ofObject(new ArgbEvaluator(),
                getColor(R.color.result_bg), getColor(R.color.accent));
        anim.setDuration(500);
        anim.addUpdateListener(a -> resultCard.setCardBackgroundColor((int)a.getAnimatedValue()));
        anim.start();
        new Handler().postDelayed(() -> resultCard.setCardBackgroundColor(
                getColor(R.color.result_bg)), 1000);
    }

    // ═════════════════════════════════════════════════════════════
    // Asset helper
    // ═════════════════════════════════════════════════════════════

    public static String assetFilePath(Context context, String assetName) throws Exception {
        File file = new File(context.getFilesDir(), assetName);
        if (file.exists()) file.delete();
        try (InputStream is = context.getAssets().open(assetName);
             OutputStream os = new FileOutputStream(file)) {
            byte[] buffer = new byte[4096];
            int read;
            while ((read = is.read(buffer)) != -1) os.write(buffer, 0, read);
        }
        return file.getAbsolutePath();
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, @NonNull String[] permissions,
                                           @NonNull int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == PERMISSION_REQUEST && grantResults.length > 0
                && grantResults[0] != PackageManager.PERMISSION_GRANTED)
            Toast.makeText(this, "Camera permission required", Toast.LENGTH_SHORT).show();
    }
}