package com.detector.mask.service;

import com.detector.mask.model.DetectionResult;
import com.detector.mask.model.ProcessingStep;
import org.opencv.core.*;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;
import org.opencv.objdetect.CascadeClassifier;
import org.springframework.core.io.ClassPathResource;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;
import jakarta.annotation.PostConstruct;
import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.Base64;
import java.util.List;

@Service
public class FaceDetectionService {

    private CascadeClassifier faceCascade;

    @PostConstruct
    public void init() throws IOException {
        ClassPathResource resource = new ClassPathResource("models/haarcascade_frontalface_default.xml");
        File tempFile = File.createTempFile("haarcascade", ".xml");
        Files.copy(resource.getInputStream(), tempFile.toPath(), StandardCopyOption.REPLACE_EXISTING);
        faceCascade = new CascadeClassifier(tempFile.getAbsolutePath());

        if (faceCascade.empty()) {
            throw new RuntimeException("Error loading face model");
        }

        System.out.println("✅ Face detection model loaded!");
    }

    public DetectionResult detectMask(MultipartFile file) throws IOException {
        File tempFile = File.createTempFile("upload", ".jpg");
        file.transferTo(tempFile);

        List<ProcessingStep> steps = new ArrayList<>();

        // ÉTAPE 1: Image originale
        Mat image = Imgcodecs.imread(tempFile.getAbsolutePath());
        steps.add(createStep(1, "Image Originale",
                "Image uploadée par l'utilisateur", image));

        // ÉTAPE 2: Conversion en niveaux de gris
        Mat grayImage = new Mat();
        Imgproc.cvtColor(image, grayImage, Imgproc.COLOR_BGR2GRAY);
        steps.add(createStep(2, "Conversion en Niveaux de Gris",
                "Conversion BGR → Grayscale pour la détection de visages", grayImage));

        // ÉTAPE 3: Détection des visages
        MatOfRect faceDetections = new MatOfRect();
        faceCascade.detectMultiScale(grayImage, faceDetections, 1.1, 5);
        Rect[] faces = faceDetections.toArray();

        Mat imageWithFaces = image.clone();
        for (Rect face : faces) {
            Imgproc.rectangle(imageWithFaces,
                    new Point(face.x, face.y),
                    new Point(face.x + face.width, face.y + face.height),
                    new Scalar(0, 255, 0), 3);
        }
        steps.add(createStep(3, "Détection des Visages",
                String.format("Haar Cascade a détecté %d visage(s)", faces.length), imageWithFaces));

        List<DetectionResult.FaceInfo> faceInfos = new ArrayList<>();
        boolean allMasked = true;

        // Traitement de chaque visage
        for (int i = 0; i < faces.length; i++) {
            Rect face = faces[i];

            // ÉTAPE 4: Zones d'intérêt (pour chaque visage)
            Mat imageWithRegions = image.clone();

            // Zone front (référence)
            Rect foreheadRegion = new Rect(
                    face.x + (int)(face.width * 0.15),
                    face.y + (int)(face.height * 0.1),
                    (int)(face.width * 0.7),
                    (int)(face.height * 0.2)
            );

            // Zone masque
            Rect maskRegion = new Rect(
                    face.x + (int)(face.width * 0.15),
                    face.y + (int)(face.height * 0.55),
                    (int)(face.width * 0.7),
                    (int)(face.height * 0.35)
            );

            // Dessiner les rectangles
            Imgproc.rectangle(imageWithRegions, face, new Scalar(0, 255, 0), 2);
            Imgproc.rectangle(imageWithRegions, foreheadRegion, new Scalar(255, 0, 0), 2);
            Imgproc.rectangle(imageWithRegions, maskRegion, new Scalar(0, 0, 255), 2);

            steps.add(createStep(4 + (i * 4),
                    String.format("Visage %d - Zones d'Analyse", i + 1),
                    "VERT=Visage | BLEU=Front (référence) | ROUGE=Zone masque",
                    imageWithRegions));

            // ÉTAPE 5: Extraction couleurs HSV
            Mat foreheadColor = new Mat(image, foreheadRegion);
            Mat maskColor = new Mat(image, maskRegion);

            Mat foreheadHSV = new Mat();
            Mat maskHSV = new Mat();
            Imgproc.cvtColor(foreheadColor, foreheadHSV, Imgproc.COLOR_BGR2HSV);
            Imgproc.cvtColor(maskColor, maskHSV, Imgproc.COLOR_BGR2HSV);

            // Agrandir pour visualisation
            Mat foreheadDisplay = new Mat();
            Mat maskDisplay = new Mat();
            Imgproc.resize(foreheadColor, foreheadDisplay, new Size(200, 100));
            Imgproc.resize(maskColor, maskDisplay, new Size(200, 100));

            Mat combined = new Mat(100, 400, foreheadDisplay.type());
            foreheadDisplay.copyTo(new Mat(combined, new Rect(0, 0, 200, 100)));
            maskDisplay.copyTo(new Mat(combined, new Rect(200, 0, 200, 100)));

            steps.add(createStep(5 + (i * 4),
                    String.format("Visage %d - Extraction Couleurs", i + 1),
                    "GAUCHE=Front | DROITE=Zone masque",
                    combined));

            // ÉTAPE 6: Analyse HSV
            Scalar foreheadMeanHSV = Core.mean(foreheadHSV);
            Scalar maskMeanHSV = Core.mean(maskHSV);

            Mat foreheadGray = new Mat(grayImage, foreheadRegion);
            Mat maskGray = new Mat(grayImage, maskRegion);

            double foreheadVar = calculateVariance(foreheadGray);
            double maskVar = calculateVariance(maskGray);

            String analysis = String.format(
                    "Front: H=%.1f S=%.1f V=%.1f Var=%.1f\n" +
                            "Masque: H=%.1f S=%.1f V=%.1f Var=%.1f\n" +
                            "ΔHue=%.1f ΔSat=%.1f ΔVal=%.1f",
                    foreheadMeanHSV.val[0], foreheadMeanHSV.val[1], foreheadMeanHSV.val[2], foreheadVar,
                    maskMeanHSV.val[0], maskMeanHSV.val[1], maskMeanHSV.val[2], maskVar,
                    Math.abs(maskMeanHSV.val[0] - foreheadMeanHSV.val[0]),
                    Math.abs(maskMeanHSV.val[1] - foreheadMeanHSV.val[1]),
                    Math.abs(maskMeanHSV.val[2] - foreheadMeanHSV.val[2])
            );

            steps.add(createStep(6 + (i * 4),
                    String.format("Visage %d - Analyse HSV", i + 1),
                    analysis, combined));

            // ÉTAPE 7: Décision
            boolean hasMask = detectMaskSimplified(image, grayImage, face);
            double confidence = hasMask ? 0.80 : 0.75;

            Mat resultImage = image.clone();
            Imgproc.rectangle(resultImage, face,
                    hasMask ? new Scalar(0, 255, 0) : new Scalar(0, 0, 255), 3);
            Imgproc.putText(resultImage,
                    hasMask ? "MASK" : "NO MASK",
                    new Point(face.x, face.y - 10),
                    Imgproc.FONT_HERSHEY_SIMPLEX, 0.9,
                    hasMask ? new Scalar(0, 255, 0) : new Scalar(0, 0, 255), 2);

            steps.add(createStep(7 + (i * 4),
                    String.format("Visage %d - DÉCISION", i + 1),
                    String.format("%s (confiance: %.0f%%)",
                            hasMask ? "✅ MASQUE DÉTECTÉ" : "❌ PAS DE MASQUE",
                            confidence * 100),
                    resultImage));

            if (!hasMask) {
                allMasked = false;
            }

            faceInfos.add(DetectionResult.FaceInfo.builder()
                    .x(face.x).y(face.y)
                    .width(face.width).height(face.height)
                    .hasMask(hasMask)
                    .confidence(confidence)
                    .build());
        }

        // ÉTAPE FINALE: Résultat global
        Mat finalImage = image.clone();
        for (int i = 0; i < faces.length; i++) {
            Rect face = faces[i];
            boolean hasMask = faceInfos.get(i).isHasMask();
            Imgproc.rectangle(finalImage, face,
                    hasMask ? new Scalar(0, 255, 0) : new Scalar(0, 0, 255), 3);
            Imgproc.putText(finalImage,
                    hasMask ? "MASK" : "NO MASK",
                    new Point(face.x, face.y - 10),
                    Imgproc.FONT_HERSHEY_SIMPLEX, 0.9,
                    hasMask ? new Scalar(0, 255, 0) : new Scalar(0, 0, 255), 2);
        }

        String status = faces.length == 0 ? "NO FACE" : (allMasked ? "COMPLIANT" : "NON-COMPLIANT");
        steps.add(createStep(steps.size() + 1, "RÉSULTAT FINAL",
                String.format("Status: %s | %d visage(s) | %s",
                        status, faces.length,
                        allMasked ? "Tous portent un masque" : "Masque manquant"),
                finalImage));

        tempFile.delete();

        String message = faces.length == 0 ? "No face detected" :
                (allMasked ? "All faces wearing masks" : "No mask detected");

        return DetectionResult.builder()
                .maskDetected(allMasked)
                .numberOfFaces(faces.length)
                .faces(faceInfos)
                .status(status)
                .message(message)
                .timestamp(LocalDateTime.now())
                .processingSteps(steps)
                .build();
    }

    private ProcessingStep createStep(int stepNumber, String title, String description, Mat image) {
        MatOfByte matOfByte = new MatOfByte();
        Imgcodecs.imencode(".jpg", image, matOfByte);
        byte[] byteArray = matOfByte.toArray();
        String base64Image = Base64.getEncoder().encodeToString(byteArray);

        return ProcessingStep.builder()
                .stepNumber(stepNumber)
                .title(title)
                .description(description)
                .imageBase64("data:image/jpeg;base64," + base64Image)
                .build();
    }

    private boolean detectMaskSimplified(Mat image, Mat grayImage, Rect face) {
        Rect foreheadRegion = new Rect(
                face.x + (int)(face.width * 0.15),
                face.y + (int)(face.height * 0.1),
                (int)(face.width * 0.7),
                (int)(face.height * 0.2)
        );

        Rect maskRegion = new Rect(
                face.x + (int)(face.width * 0.15),
                face.y + (int)(face.height * 0.55),
                (int)(face.width * 0.7),
                (int)(face.height * 0.35)
        );

        Mat foreheadColor = new Mat(image, foreheadRegion);
        Mat maskColor = new Mat(image, maskRegion);
        Mat foreheadGray = new Mat(grayImage, foreheadRegion);
        Mat maskGray = new Mat(grayImage, maskRegion);

        Mat foreheadHSV = new Mat();
        Mat maskHSV = new Mat();
        Imgproc.cvtColor(foreheadColor, foreheadHSV, Imgproc.COLOR_BGR2HSV);
        Imgproc.cvtColor(maskColor, maskHSV, Imgproc.COLOR_BGR2HSV);

        Scalar foreheadMeanHSV = Core.mean(foreheadHSV);
        Scalar maskMeanHSV = Core.mean(maskHSV);

        double foreheadHue = foreheadMeanHSV.val[0];
        double maskHue = maskMeanHSV.val[0];
        double foreheadSat = foreheadMeanHSV.val[1];
        double maskSat = maskMeanHSV.val[1];
        double foreheadVal = foreheadMeanHSV.val[2];
        double maskVal = maskMeanHSV.val[2];

        Scalar foreheadMeanGray = Core.mean(foreheadGray);
        Scalar maskMeanGray = Core.mean(maskGray);
        double foreheadBr = foreheadMeanGray.val[0];
        double maskBr = maskMeanGray.val[0];

        double foreheadVar = calculateVariance(foreheadGray);
        double maskVar = calculateVariance(maskGray);

        double hueDiff = Math.abs(maskHue - foreheadHue);
        double satDiff = Math.abs(maskSat - foreheadSat);
        double valDiff = Math.abs(maskVal - foreheadVal);
        double brDiff = Math.abs(maskBr - foreheadBr);

        int maskScore = 0;

        if (hueDiff > 40) maskScore += 5;
        else if (hueDiff > 25) maskScore += 3;
        else if (hueDiff > 15) maskScore += 2;

        if (satDiff > 20) maskScore += 3;
        else if (satDiff > 10) maskScore += 2;
        else if (satDiff > 5) maskScore += 1;

        if (valDiff > 30) maskScore += 2;
        else if (valDiff > 15) maskScore += 1;

        if (brDiff > 25) maskScore += 2;
        else if (brDiff > 12) maskScore += 1;

        if (maskBr > 200 || maskBr < 70) maskScore += 2;
        if (maskVar < 25) maskScore += 2;
        else if (maskVar < 35) maskScore += 1;

        if (maskSat < 20) maskScore += 2;
        if (maskSat > 50 && hueDiff > 20) maskScore += 2;

        return maskScore >= 6;
    }

    private double calculateVariance(Mat grayMat) {
        MatOfDouble mean = new MatOfDouble();
        MatOfDouble stddev = new MatOfDouble();
        Core.meanStdDev(grayMat, mean, stddev);
        return stddev.get(0, 0)[0];
    }
}