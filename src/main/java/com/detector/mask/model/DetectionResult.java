package com.detector.mask.model;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;
import java.time.LocalDateTime;
import java.util.List;

@Data
@Builder
@AllArgsConstructor
@NoArgsConstructor
public class DetectionResult {
    private boolean maskDetected;
    private int numberOfFaces;
    private List<FaceInfo> faces;
    private String status;
    private String message;
    private LocalDateTime timestamp;
    private List<ProcessingStep> processingSteps;

    @Data
    @Builder
    @AllArgsConstructor
    @NoArgsConstructor
    public static class FaceInfo {
        private int x;
        private int y;
        private int width;
        private int height;
        private boolean hasMask;
        private double confidence;
    }
}