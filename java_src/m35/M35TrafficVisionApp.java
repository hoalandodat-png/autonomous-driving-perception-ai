package m35;

import javax.imageio.ImageIO;
import javax.swing.BorderFactory;
import javax.swing.ImageIcon;
import javax.swing.JButton;
import javax.swing.JComboBox;
import javax.swing.JFileChooser;
import javax.swing.JFrame;
import javax.swing.JLabel;
import javax.swing.JOptionPane;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JSlider;
import javax.swing.JTable;
import javax.swing.SwingConstants;
import javax.swing.SwingUtilities;
import javax.swing.UIManager;
import javax.swing.filechooser.FileNameExtensionFilter;
import javax.swing.table.DefaultTableModel;
import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.GridLayout;
import java.awt.Image;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Ứng dụng Desktop Java (Swing + Microsoft ONNX Runtime) cho Hệ thống Nhận thức Thị giác Giao thông Xe Tự Hành.
 * So sánh trực tiếp mô hình TRƯỚC tối ưu (M0_baseline_best.onnx · 640px) và SAU tối ưu
 * (Champion_yolo26m_4class_1280.onnx · 1280px / Champion_4class_adas_1280.onnx · 1280px / Champion_6class_core.onnx · 960px / Champion_current.onnx · 960px).
 *
 * - Chạy giao diện Desktop: bấm nút Run trực tiếp trên IntelliJ IDEA hoặc chạy run_java_demo.bat.
 * - Chạy kiểm thử dòng lệnh (CLI): truyền tham số --cli
 */
public class M35TrafficVisionApp extends JFrame {

    private static final List<String> PRIORITY_RESCUED = List.of(
        "c807cb19-7e09cb11.jpg",
        "bcec9d23-1430d31c.jpg",
        "c7cb4a74-ec912bd8.jpg",
        "c159a842-cdc7a8cd.jpg",
        "c0efbe92-541cb3fa.jpg",
        "bca10f4f-2deaf782.jpg"
    );

    private final Path rootDir;
    private final Yolo26OnnxDetector m0Detector;
    private final Yolo26OnnxDetector m3Detector;

    private final JComboBox<String> splitCombo;
    private final JComboBox<Path> imageCombo;
    private final JSlider confSlider;
    private final JLabel confValueLabel;
    private final JLabel beforeTitleLabel;
    private final JLabel afterTitleLabel;
    private final JLabel beforeImageLabel;
    private final JLabel afterImageLabel;
    private final DefaultTableModel classTableModel;

    private Path currentExternalImage = null;
    private BufferedImage lastCombinedOutput = null;

    public M35TrafficVisionApp(Path rootDir) throws Exception {
        super("Hệ thống Nhận thức Thị giác Giao thông cho Xe Tự Hành — Java ONNX Runtime");
        this.rootDir = rootDir;

        Path m0Path = rootDir.resolve("checkpoints").resolve("M0_baseline_best.onnx");
        Path y26mPath = rootDir.resolve("checkpoints").resolve("Champion_yolo26m_4class_1280.onnx");
        Path adas4Path = rootDir.resolve("checkpoints").resolve("Champion_4class_adas_1280.onnx");
        Path core6Path = rootDir.resolve("checkpoints").resolve("Champion_6class_core.onnx");
        Path champ10Path = rootDir.resolve("checkpoints").resolve("Champion_current.onnx");
        Path m3Path = Files.exists(y26mPath) ? y26mPath : (Files.exists(adas4Path) ? adas4Path : (Files.exists(core6Path) ? core6Path : (Files.exists(champ10Path) ? champ10Path : rootDir.resolve("checkpoints").resolve("M3_bonus_aug_best.onnx"))));
        this.m0Detector = new Yolo26OnnxDetector(m0Path);
        this.m3Detector = new Yolo26OnnxDetector(m3Path);

        setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        setSize(1440, 860);
        setLocationRelativeTo(null);
        setLayout(new BorderLayout(10, 10));

        // 1. Thanh công cụ điều khiển phía trên
        JPanel topBar = new JPanel(new FlowLayout(FlowLayout.LEFT, 12, 8));
        topBar.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createMatteBorder(0, 0, 1, 0, new Color(203, 213, 225)),
            BorderFactory.createEmptyBorder(4, 8, 4, 8)
        ));

        topBar.add(new JLabel("Tập dữ liệu:"));
        splitCombo = new JComboBox<>(new String[]{"test_hard (Đêm / Mưa / Nhỏ / Khuất)", "test_normal (Giao thông thường)"});
        topBar.add(splitCombo);

        topBar.add(new JLabel("Ảnh BDD100K:"));
        imageCombo = new JComboBox<>();
        imageCombo.setPreferredSize(new Dimension(260, 28));
        imageCombo.setRenderer((list, value, index, isSelected, cellHasFocus) -> {
            JLabel lbl = new JLabel(value != null ? value.getFileName().toString() : "");
            lbl.setOpaque(true);
            lbl.setBorder(BorderFactory.createEmptyBorder(2, 6, 2, 6));
            lbl.setBackground(isSelected ? new Color(37, 99, 235) : Color.WHITE);
            lbl.setForeground(isSelected ? Color.WHITE : Color.DARK_GRAY);
            return lbl;
        });
        topBar.add(imageCombo);

        JButton uploadBtn = new JButton("Chọn ảnh ngoài...");
        topBar.add(uploadBtn);

        topBar.add(new JLabel("Ngưỡng tự tin (Conf):"));
        confSlider = new JSlider(15, 75, 25);
        confSlider.setPreferredSize(new Dimension(140, 28));
        topBar.add(confSlider);
        confValueLabel = new JLabel("0.25");
        confValueLabel.setFont(new Font("Segoe UI", Font.BOLD, 13));
        topBar.add(confValueLabel);

        JButton saveBtn = new JButton("Lưu ảnh so sánh (.jpg)");
        topBar.add(saveBtn);

        add(topBar, BorderLayout.NORTH);

        // 2. Khu vực hiển thị song song TRƯỚC (M0) vs SAU (M3)
        JPanel compareGrid = new JPanel(new GridLayout(1, 2, 12, 0));
        compareGrid.setBorder(BorderFactory.createEmptyBorder(0, 12, 0, 12));

        JPanel leftCard = new JPanel(new BorderLayout(0, 6));
        leftCard.setBorder(BorderFactory.createLineBorder(new Color(203, 213, 225), 1, true));
        beforeTitleLabel = new JLabel("TRƯỚC TỐI ƯU: M0 Baseline ONNX", SwingConstants.CENTER);
        beforeTitleLabel.setFont(new Font("Segoe UI", Font.BOLD, 15));
        beforeTitleLabel.setBorder(BorderFactory.createEmptyBorder(8, 8, 4, 8));
        beforeImageLabel = new JLabel("", SwingConstants.CENTER);
        leftCard.add(beforeTitleLabel, BorderLayout.NORTH);
        leftCard.add(beforeImageLabel, BorderLayout.CENTER);

        JPanel rightCard = new JPanel(new BorderLayout(0, 6));
        rightCard.setBorder(BorderFactory.createLineBorder(new Color(37, 99, 235), 2, true));
        afterTitleLabel = new JLabel("SAU TỐI ƯU: Champion ONNX (YOLO26m/YOLO26s 1280px · 6-Class 960px · 10-Class 960px)", SwingConstants.CENTER);
        afterTitleLabel.setFont(new Font("Segoe UI", Font.BOLD, 15));
        afterTitleLabel.setForeground(new Color(29, 78, 216));
        afterTitleLabel.setBorder(BorderFactory.createEmptyBorder(8, 8, 4, 8));
        afterImageLabel = new JLabel("", SwingConstants.CENTER);
        rightCard.add(afterTitleLabel, BorderLayout.NORTH);
        rightCard.add(afterImageLabel, BorderLayout.CENTER);

        compareGrid.add(leftCard);
        compareGrid.add(rightCard);
        add(compareGrid, BorderLayout.CENTER);

        // 3. Bảng thống kê từng lớp vật thể ở phía dưới
        classTableModel = new DefaultTableModel(
            new Object[]{"Lớp vật thể (Class)", "Trước tối ưu (M0 ONNX)", "Sau tối ưu (Champion ONNX)", "Chênh lệch (Champion - M0)"}, 0
        ) {
            @Override
            public boolean isCellEditable(int row, int column) {
                return false;
            }
        };
        JTable classTable = new JTable(classTableModel);
        classTable.setRowHeight(24);
        classTable.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        classTable.getTableHeader().setFont(new Font("Segoe UI", Font.BOLD, 13));
        JScrollPane scrollPane = new JScrollPane(classTable);
        scrollPane.setPreferredSize(new Dimension(1400, 185));
        scrollPane.setBorder(BorderFactory.createTitledBorder("Bảng đối chiếu số lượng vật thể nhận diện trực tiếp bằng Java ONNX Runtime"));
        add(scrollPane, BorderLayout.SOUTH);

        // Gắn sự kiện tương tác
        splitCombo.addActionListener(e -> {
            currentExternalImage = null;
            reloadImageList();
        });
        imageCombo.addActionListener(e -> {
            if (imageCombo.getSelectedItem() != null) {
                currentExternalImage = null;
                runComparison();
            }
        });
        confSlider.addChangeListener(e -> {
            confValueLabel.setText(String.format("%.2f", confSlider.getValue() / 100.0f));
            if (!confSlider.getValueIsAdjusting()) {
                runComparison();
            }
        });
        uploadBtn.addActionListener(e -> chooseExternalImage());
        saveBtn.addActionListener(e -> saveCombinedImage());

        reloadImageList();
    }

    /**
     * Tải lại danh sách tệp ảnh từ thư mục kiểm thử tương ứng (`test_hard` hoặc `test_normal`),
     * ưu tiên đưa 6 ca cứu thành công tiêu biểu nhất lên đầu danh sách để dễ dàng quan sát ngay khi mở app.
     */
    private static Path resolveDatasetDir(Path rootDir) {
        String envDir = System.getenv("M35_DATA_DIR");
        if (envDir != null && !envDir.isBlank()) {
            return Path.of(envDir);
        }
        return rootDir.resolve("data").resolve("bdd100k_m35");
    }

    private void reloadImageList() {
        imageCombo.removeAllItems();
        String folderName = splitCombo.getSelectedIndex() == 0 ? "test_hard" : "test_normal";
        Path dir = resolveDatasetDir(rootDir).resolve("images").resolve(folderName);
        if (!Files.isDirectory(dir)) {
            splitCombo.setEnabled(false);
            imageCombo.setEnabled(false);
            beforeImageLabel.setText("<html><div style='text-align:center;color:#475569;padding:24px;'>Kho ảnh dữ liệu đang lưu bên ngoài dự án.<br>Nhấn nút <b>[Chọn ảnh ngoài...]</b> ở thanh trên để chạy đối chiếu ONNX trực tiếp.</div></html>");
            afterImageLabel.setText("<html><div style='text-align:center;color:#1d4ed8;padding:24px;'>Sẵn sàng suy luận song song <b>M0 (640px)</b> vs <b>Champion (" + m3Detector.getInputSize() + "px)</b>.</div></html>");
            return;
        }
        try {
            List<Path> all = new ArrayList<>();
            for (String pName : PRIORITY_RESCUED) {
                Path p = dir.resolve(pName);
                if (Files.exists(p)) {
                    all.add(p);
                }
            }
            try (var stream = Files.list(dir)) {
                stream.filter(p -> p.toString().toLowerCase().endsWith(".jpg"))
                      .sorted()
                      .forEach(p -> {
                          if (!all.contains(p)) {
                              all.add(p);
                          }
                      });
            }
            for (Path p : all) {
                imageCombo.addItem(p);
            }
            if (!all.isEmpty()) {
                imageCombo.setSelectedIndex(0);
            }
        } catch (Exception ex) {
            ex.printStackTrace();
        }
    }

    private void chooseExternalImage() {
        JFileChooser chooser = new JFileChooser(rootDir.toFile());
        chooser.setFileFilter(new FileNameExtensionFilter("Tệp ảnh (*.jpg, *.jpeg, *.png)", "jpg", "jpeg", "png"));
        if (chooser.showOpenDialog(this) == JFileChooser.APPROVE_OPTION) {
            currentExternalImage = chooser.getSelectedFile().toPath();
            runComparison();
        }
    }

    private void saveCombinedImage() {
        if (lastCombinedOutput == null) {
            return;
        }
        try {
            Path outPath = rootDir.resolve("artifacts_m35").resolve("reports").resolve("java_onnx_saved_comparison.jpg");
            Files.createDirectories(outPath.getParent());
            ImageIO.write(lastCombinedOutput, "jpg", outPath.toFile());
            JOptionPane.showMessageDialog(this, "Đã lưu ảnh so sánh tại:\n" + outPath, "Lưu thành công", JOptionPane.INFORMATION_MESSAGE);
        } catch (Exception ex) {
            JOptionPane.showMessageDialog(this, "Lỗi lưu ảnh: " + ex.getMessage(), "Lỗi", JOptionPane.ERROR_MESSAGE);
        }
    }

    /**
     * Chạy đồng thời cả 2 mô hình ONNX (`M0` Trước tối ưu và `M3` Sau tối ưu) trên bức ảnh đang chọn,
     * cập nhật song song 2 khung hiển thị ảnh, thời gian xử lý (ms / FPS) và bảng thống kê từng lớp ở đáy cửa sổ.
     */
    private void runComparison() {
        Path targetPath = currentExternalImage != null ? currentExternalImage : (Path) imageCombo.getSelectedItem();
        if (targetPath == null || !Files.exists(targetPath)) {
            return;
        }
        try {
            BufferedImage src = ImageIO.read(targetPath.toFile());
            if (src == null) {
                return;
            }
            float conf = confSlider.getValue() / 100.0f;

            Yolo26OnnxDetector.InferenceResult res0 = m0Detector.predict(src, conf, 0.45f);
            Yolo26OnnxDetector.InferenceResult res3 = m3Detector.predict(src, conf, 0.45f);

            BufferedImage vis0 = Yolo26OnnxDetector.renderDetections(src, res0.detections());
            BufferedImage vis3 = Yolo26OnnxDetector.renderDetections(src, res3.detections());

            int delta = res3.detections().size() - res0.detections().size();
            String deltaTxt = delta >= 0 ? "+" + delta : String.valueOf(delta);

            beforeTitleLabel.setText(String.format(
                "TRƯỚC (M0 ONNX): %d vật thể  |  %.1f ms (%.1f FPS)",
                res0.detections().size(), res0.latencyMs(), 1000.0 / Math.max(1.0, res0.latencyMs())
            ));
            afterTitleLabel.setText(String.format(
                "SAU TỐI ƯU (Champion %dpx ONNX): %d vật thể (%s so với M0)  |  %.1f ms (%.1f FPS)",
                m3Detector.getInputSize(), res3.detections().size(), deltaTxt, res3.latencyMs(), 1000.0 / Math.max(1.0, res3.latencyMs())
            ));

            int dispW = Math.max(580, (getWidth() - 60) / 2);
            int dispH = Math.round(dispW * ((float) src.getHeight() / src.getWidth()));
            if (dispH > 460) {
                dispH = 460;
                dispW = Math.round(dispH * ((float) src.getWidth() / src.getHeight()));
            }
            beforeImageLabel.setIcon(new ImageIcon(scaleSmooth(vis0, dispW, dispH)));
            afterImageLabel.setIcon(new ImageIcon(scaleSmooth(vis3, dispW, dispH)));

            // Ghép sẵn ảnh đôi phục vụ nút Lưu
            lastCombinedOutput = new BufferedImage(vis0.getWidth() * 2, vis0.getHeight(), BufferedImage.TYPE_INT_RGB);
            Graphics2D gComb = lastCombinedOutput.createGraphics();
            gComb.drawImage(vis0, 0, 0, null);
            gComb.drawImage(vis3, vis0.getWidth(), 0, null);
            gComb.dispose();

            // Cập nhật bảng thống kê từng class (hỗ trợ động cả 10-Class, 6-Class và 4-Class ADAS 'vehicle')
            Map<String, int[]> counts = new LinkedHashMap<>();
            for (String c : Yolo26OnnxDetector.CLASSES) {
                counts.put(c, new int[]{0, 0});
            }
            counts.putIfAbsent("vehicle", new int[]{0, 0});
            for (var d : res0.detections()) {
                counts.computeIfAbsent(d.className(), k -> new int[]{0, 0})[0]++;
            }
            for (var d : res3.detections()) {
                counts.computeIfAbsent(d.className(), k -> new int[]{0, 0})[1]++;
            }
            classTableModel.setRowCount(0);
            for (var entry : counts.entrySet()) {
                int c0 = entry.getValue()[0];
                int c3 = entry.getValue()[1];
                if (c0 > 0 || c3 > 0) {
                    int diff = c3 - c0;
                    classTableModel.addRow(new Object[]{
                        entry.getKey(), c0, c3, (diff > 0 ? "+" + diff : String.valueOf(diff))
                    });
                }
            }
        } catch (Exception ex) {
            ex.printStackTrace();
        }
    }

    private static Image scaleSmooth(BufferedImage img, int w, int h) {
        BufferedImage scaled = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        Graphics2D g2 = scaled.createGraphics();
        g2.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g2.drawImage(img, 0, 0, w, h, null);
        g2.dispose();
        return scaled;
    }

    /**
     * Chế độ kiểm thử dòng lệnh không giao diện (`--cli` / `--test`):
     * Dùng để kiểm tra nhanh tốc độ suy luận và kết xuất tệp ảnh đối chiếu mẫu ra thư mục báo cáo.
     */
    private static void runCliVerification(Path rootDir) throws Exception {
        Path m0Path = rootDir.resolve("checkpoints").resolve("M0_baseline_best.onnx");
        Path y26mPath = rootDir.resolve("checkpoints").resolve("Champion_yolo26m_4class_1280.onnx");
        Path adas4Path = rootDir.resolve("checkpoints").resolve("Champion_4class_adas_1280.onnx");
        Path core6Path = rootDir.resolve("checkpoints").resolve("Champion_6class_core.onnx");
        Path champ10Path = rootDir.resolve("checkpoints").resolve("Champion_current.onnx");
        Path m3Path = Files.exists(y26mPath) ? y26mPath : (Files.exists(adas4Path) ? adas4Path : (Files.exists(core6Path) ? core6Path : (Files.exists(champ10Path) ? champ10Path : rootDir.resolve("checkpoints").resolve("M3_bonus_aug_best.onnx"))));
        System.out.println("=== KIỂM THỬ SỰ VẬN HÀNH CỦA JAVA ONNX RUNTIME (M0 vs CHAMPION) ===");
        System.out.println("Java Version   : " + System.getProperty("java.version"));
        System.out.println("Model Baseline : " + m0Path.getFileName());
        System.out.println("Model Champion : " + m3Path.getFileName());

        try (Yolo26OnnxDetector d0 = new Yolo26OnnxDetector(m0Path);
             Yolo26OnnxDetector d3 = new Yolo26OnnxDetector(m3Path)) {

            Path hardDir = resolveDatasetDir(rootDir).resolve("images").resolve("test_hard");
            if (!Files.isDirectory(hardDir)) {
                System.out.printf("Đã nạp thành công M0 (%dx%d) và Champion (%dx%d). Kho ảnh dữ liệu đang tách ngoài dự án.%n",
                    d0.getInputSize(), d0.getInputSize(), d3.getInputSize(), d3.getInputSize());
                return;
            }
            for (String fname : PRIORITY_RESCUED.subList(0, 3)) {
                Path imgPath = hardDir.resolve(fname);
                if (!Files.exists(imgPath)) {
                    continue;
                }
                BufferedImage img = ImageIO.read(imgPath.toFile());
                var r0 = d0.predict(img, 0.25f, 0.45f);
                var r3 = d3.predict(img, 0.25f, 0.45f);
                System.out.printf(
                    "Ảnh %-22s | M0: %2d vật thể (%6.1f ms) | M3: %2d vật thể (%6.1f ms) | Chênh lệch: %+d%n",
                    fname, r0.detections().size(), r0.latencyMs(), r3.detections().size(), r3.latencyMs(),
                    r3.detections().size() - r0.detections().size()
                );

                if (fname.equals(PRIORITY_RESCUED.get(0))) {
                    BufferedImage v0 = Yolo26OnnxDetector.renderDetections(img, r0.detections());
                    BufferedImage v3 = Yolo26OnnxDetector.renderDetections(img, r3.detections());
                    BufferedImage sideBySide = new BufferedImage(v0.getWidth() * 2, v0.getHeight(), BufferedImage.TYPE_INT_RGB);
                    Graphics2D g = sideBySide.createGraphics();
                    g.drawImage(v0, 0, 0, null);
                    g.drawImage(v3, v0.getWidth(), 0, null);
                    g.dispose();
                    Path outFile = rootDir.resolve("artifacts_m35").resolve("reports").resolve("java_onnx_before_vs_after.jpg");
                    ImageIO.write(sideBySide, "jpg", outFile.toFile());
                    System.out.println("Đã xuất ảnh kiểm chứng từ Java -> " + outFile);
                }
            }
        }
    }

    public static void main(String[] args) throws Exception {
        Path rootDir = Path.of(System.getProperty("user.dir"));
        if (args.length > 0 && (args[0].equalsIgnoreCase("--cli") || args[0].equalsIgnoreCase("--test"))) {
            runCliVerification(rootDir);
            return;
        }
        UIManager.setLookAndFeel(UIManager.getSystemLookAndFeelClassName());
        SwingUtilities.invokeLater(() -> {
            try {
                M35TrafficVisionApp app = new M35TrafficVisionApp(rootDir);
                app.setVisible(true);
            } catch (Exception e) {
                e.printStackTrace();
                JOptionPane.showMessageDialog(null, "Lỗi khởi tạo Java ONNX: " + e.getMessage(), "Lỗi", JOptionPane.ERROR_MESSAGE);
            }
        });
    }
}
