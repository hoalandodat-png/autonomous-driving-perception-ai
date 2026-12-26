package m35;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;

import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Font;
import java.awt.FontMetrics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.nio.FloatBuffer;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/**
 * Bộ suy luận YOLO26m / YOLO26s bằng Java thuần + Microsoft ONNX Runtime.
 * Tự động nhận diện độ phân giải đầu vào (640x640, 960x960 hoặc Full-HD 1280x1280)
 * và sơ đồ danh mục lớp (4-class ADAS, 6-class Core hoặc 10-class BDD100K),
 * thực hiện chuẩn Letterbox giữ nguyên tỉ lệ 16:9 và giải mã trực tiếp sang tọa độ ảnh gốc.
 */
public class Yolo26OnnxDetector implements AutoCloseable {

    public static final int INPUT_SIZE = 640;

    public static final String[] CLASSES = {
        "person", "rider", "car", "truck", "bus",
        "train", "motor", "bike", "traffic light", "traffic sign"
    };

    public static final String[] CLASSES_CORE6 = {
        "person", "car", "truck", "bus", "traffic light", "traffic sign"
    };

    public static final String[] CLASSES_ADAS4 = {
        "person", "vehicle", "traffic light", "traffic sign"
    };

    private static final Color[] PALETTE = {
        new Color(239, 68, 68),    // 0: person (Red)
        new Color(249, 115, 22),   // 1: rider (Orange)
        new Color(37, 99, 235),    // 2: car (Blue)
        new Color(124, 58, 237),   // 3: truck (Purple)
        new Color(14, 165, 233),   // 4: bus (Sky)
        new Color(236, 72, 153),   // 5: train (Pink)
        new Color(234, 179, 8),    // 6: motor (Amber)
        new Color(16, 185, 129),   // 7: bike (Emerald)
        new Color(245, 158, 11),   // 8: traffic light (Yellow-Orange)
        new Color(6, 182, 212)     // 9: traffic sign (Cyan)
    };

    public record Detection(int classId, String className, float confidence, float x1, float y1, float x2, float y2) {
        public float area() {
            return Math.max(0f, x2 - x1) * Math.max(0f, y2 - y1);
        }
    }

    public record InferenceResult(List<Detection> detections, double latencyMs) {}

    private final OrtEnvironment env;
    private final OrtSession session;
    private final String inputName;
    private final int inputSize;

    /**
     * Khởi tạo phiên làm việc ONNX Runtime từ đường dẫn tệp mô hình (.onnx).
     * Tự động nhận diện độ phân giải đầu vào của mô hình (640x640, 960x960 hoặc 1280x1280).
     */
    public Yolo26OnnxDetector(Path onnxModelPath) throws OrtException {
        this.env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        opts.setIntraOpNumThreads(Math.max(2, Runtime.getRuntime().availableProcessors() / 2));
        this.session = env.createSession(onnxModelPath.toString(), opts);
        this.inputName = session.getInputNames().iterator().next();

        int detectedSize = INPUT_SIZE;
        NodeInfo info = session.getInputInfo().get(this.inputName);
        if (info != null && info.getInfo() instanceof TensorInfo ti) {
            long[] dims = ti.getShape();
            if (dims.length >= 4 && dims[2] > 0) {
                detectedSize = (int) dims[2];
            }
        }
        this.inputSize = detectedSize;
    }

    public int getInputSize() {
        return inputSize;
    }

    /**
     * Thực hiện suy luận nhận diện đối tượng trên một khung hình BufferedImage:
     * Bước 1: Co giãn ảnh giữ nguyên tỉ lệ khung hình (Letterbox 640x640, viền xám RGB 114).
     * Bước 2: Chuẩn hóa điểm ảnh từ [0..255] sang mảng thực [0.0..1.0] theo thứ tự kênh NCHW.
     * Bước 3: Chạy đồ thị ONNX và giải mã tọa độ hộp dự đoán ngược về kích thước ảnh gốc.
     * Bước 4: Lọc chồng lấp theo từng lớp (Class-Aware IoU Filter) và trả về danh sách kết quả kèm độ trễ (ms).
     */
    public InferenceResult predict(BufferedImage image, float confThresh, float iouThresh) throws OrtException {
        long t0 = System.nanoTime();

        int origW = image.getWidth();
        int origH = image.getHeight();
        float scale = Math.min((float) inputSize / origW, (float) inputSize / origH);
        int newW = Math.round(origW * scale);
        int newH = Math.round(origH * scale);
        int padX = (inputSize - newW) / 2;
        int padY = (inputSize - newH) / 2;

        // 1. Letterbox resize vào khung vuông (640 hoặc 960) với nền xám chuẩn Ultralytics (114, 114, 114)
        BufferedImage letterboxed = new BufferedImage(inputSize, inputSize, BufferedImage.TYPE_INT_RGB);
        Graphics2D g2 = letterboxed.createGraphics();
        g2.setColor(new Color(114, 114, 114));
        g2.fillRect(0, 0, inputSize, inputSize);
        g2.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g2.drawImage(image, padX, padY, newW, newH, null);
        g2.dispose();

        // 2. Chuyển sang mảng NCHW [1, 3, inputSize, inputSize] chuẩn hóa [0..1]
        int hw = inputSize * inputSize;
        float[] chw = new float[3 * hw];
        int[] rgbPixels = letterboxed.getRGB(0, 0, inputSize, inputSize, null, 0, inputSize);
        for (int i = 0; i < hw; i++) {
            int p = rgbPixels[i];
            chw[i]          = ((p >> 16) & 0xFF) / 255.0f; // R
            chw[hw + i]     = ((p >> 8)  & 0xFF) / 255.0f; // G
            chw[2 * hw + i] = (p & 0xFF)         / 255.0f; // B
        }

        long[] shape = {1, 3, inputSize, inputSize};
        List<Detection> rawDetections = new ArrayList<>();

        try (OnnxTensor inputTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(chw), shape);
             OrtSession.Result result = session.run(java.util.Collections.singletonMap(inputName, inputTensor))) {

            Object rawVal = result.get(0).getValue();
            float[][][] out = (float[][][]) rawVal;

            // Tự động nhận diện sơ đồ 4 lớp ADAS ([1, 8, N]), 6 lớp cốt lõi ([1, 10, N]) hoặc 10 lớp ([1, 14, N])
            String[] activeClasses = (out[0].length == 4 + CLASSES_ADAS4.length)
                ? CLASSES_ADAS4
                : ((out[0].length == 4 + CLASSES_CORE6.length) ? CLASSES_CORE6 : CLASSES);
            if (out[0].length == 4 + activeClasses.length) {
                int numAnchors = out[0][0].length;
                for (int a = 0; a < numAnchors; a++) {
                    int bestCls = -1;
                    float bestScore = confThresh;
                    for (int c = 0; c < activeClasses.length; c++) {
                        float sc = out[0][4 + c][a];
                        if (sc >= bestScore) {
                            bestScore = sc;
                            bestCls = c;
                        }
                    }
                    if (bestCls >= 0) {
                        float cx = out[0][0][a];
                        float cy = out[0][1][a];
                        float bw = out[0][2][a];
                        float bh = out[0][3][a];

                        float x1 = clamp(((cx - bw / 2f) - padX) / scale, 0f, origW);
                        float y1 = clamp(((cy - bh / 2f) - padY) / scale, 0f, origH);
                        float x2 = clamp(((cx + bw / 2f) - padX) / scale, 0f, origW);
                        float y2 = clamp(((cy + bh / 2f) - padY) / scale, 0f, origH);
                        if (x2 - x1 >= 2f && y2 - y1 >= 2f) {
                            rawDetections.add(new Detection(bestCls, activeClasses[bestCls], bestScore, x1, y1, x2, y2));
                        }
                    }
                }
            } else if (out[0][0].length == 6) {
                for (float[] row : out[0]) {
                    float score = row[4];
                    int clsId = Math.round(row[5]);
                    if (score >= confThresh && clsId >= 0 && clsId < CLASSES.length) {
                        float x1 = clamp((row[0] - padX) / scale, 0f, origW);
                        float y1 = clamp((row[1] - padY) / scale, 0f, origH);
                        float x2 = clamp((row[2] - padX) / scale, 0f, origW);
                        float y2 = clamp((row[3] - padY) / scale, 0f, origH);
                        if (x2 - x1 >= 2f && y2 - y1 >= 2f) {
                            rawDetections.add(new Detection(clsId, CLASSES[clsId], score, x1, y1, x2, y2));
                        }
                    }
                }
            }
        }

        List<Detection> finalBoxes = classAwareFilter(rawDetections, iouThresh);
        double elapsedMs = (System.nanoTime() - t0) / 1_000_000.0;
        return new InferenceResult(finalBoxes, elapsedMs);
    }

    /**
     * Thuật toán lọc hộp trùng lặp theo từng lớp đối tượng (Class-Aware Greedy Filtering):
     * Sắp xếp hộp dự đoán giảm dần theo độ tự tin và loại bỏ các hộp cùng lớp bị đè lên nhau quá ngưỡng IoU.
     */
    private static List<Detection> classAwareFilter(List<Detection> candidates, float iouThresh) {
        candidates.sort(Comparator.comparingDouble(Detection::confidence).reversed());
        List<Detection> kept = new ArrayList<>();
        for (Detection cand : candidates) {
            boolean overlap = false;
            for (Detection prev : kept) {
                if (prev.classId() == cand.classId() && computeIoU(prev, cand) > iouThresh) {
                    overlap = true;
                    break;
                }
            }
            if (!overlap) {
                kept.add(cand);
            }
        }
        return kept;
    }

    private static float computeIoU(Detection a, Detection b) {
        float ix1 = Math.max(a.x1(), b.x1());
        float iy1 = Math.max(a.y1(), b.y1());
        float ix2 = Math.min(a.x2(), b.x2());
        float iy2 = Math.min(a.y2(), b.y2());
        float inter = Math.max(0f, ix2 - ix1) * Math.max(0f, iy2 - iy1);
        float union = a.area() + b.area() - inter + 1e-6f;
        return inter / union;
    }

    private static float clamp(float val, float lo, float hi) {
        return Math.max(lo, Math.min(hi, val));
    }

    /**
     * Vẽ trực quan các hộp giới hạn (Bounding Boxes) và nhãn tên lớp + phần trăm độ tự tin
     * lên bản sao của ảnh gốc với chế độ khử răng cưa (Anti-Aliasing) sắc nét của Java2D.
     */
    public static BufferedImage renderDetections(BufferedImage src, List<Detection> detections) {
        BufferedImage canvas = new BufferedImage(src.getWidth(), src.getHeight(), BufferedImage.TYPE_INT_RGB);
        Graphics2D g = canvas.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
        g.drawImage(src, 0, 0, null);

        g.setStroke(new BasicStroke(2.4f));
        Font font = new Font("Segoe UI", Font.BOLD, 13);
        g.setFont(font);
        FontMetrics fm = g.getFontMetrics();

        for (Detection d : detections) {
            Color c = PALETTE[d.classId() % PALETTE.length];
            int x = Math.round(d.x1());
            int y = Math.round(d.y1());
            int w = Math.round(d.x2() - d.x1());
            int h = Math.round(d.y2() - d.y1());

            g.setColor(c);
            g.drawRect(x, y, w, h);

            String label = String.format("%s %.0f%%", d.className(), d.confidence() * 100f);
            int tw = fm.stringWidth(label) + 8;
            int th = fm.getHeight() + 2;
            int ly = Math.max(th, y);
            g.fillRect(x, ly - th, tw, th);
            g.setColor(Color.WHITE);
            g.drawString(label, x + 4, ly - fm.getDescent() - 1);
        }
        g.dispose();
        return canvas;
    }

    @Override
    public void close() throws OrtException {
        session.close();
    }
}
