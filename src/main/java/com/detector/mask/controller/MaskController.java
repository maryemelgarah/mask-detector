package com.detector.mask.controller;

import com.detector.mask.model.DetectionResult;
import com.detector.mask.service.FaceDetectionService;
import lombok.RequiredArgsConstructor;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;
import java.io.IOException;

@RestController
@RequestMapping("/api")
@RequiredArgsConstructor
@CrossOrigin(origins = "*")
public class MaskController {

    private final FaceDetectionService faceDetectionService;

    @PostMapping("/detect")
    public ResponseEntity<DetectionResult> detectMask(@RequestParam("image") MultipartFile file) {
        try {
            DetectionResult result = faceDetectionService.detectMask(file);
            return ResponseEntity.ok(result);
        } catch (IOException e) {
            return ResponseEntity.badRequest().build();
        }
    }

    @GetMapping("/health")
    public ResponseEntity<String> health() {
        return ResponseEntity.ok("{\"status\":\"OK\"}");
    }
}