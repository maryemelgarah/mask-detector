package com.detector.mask;

import nu.pattern.OpenCV;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

@SpringBootApplication
public class MaskDetectorApplication {

    public static void main(String[] args) {
        OpenCV.loadLocally();
        SpringApplication.run(MaskDetectorApplication.class, args);
        System.out.println("MaskGuard started on http://localhost:8080");
    }
}