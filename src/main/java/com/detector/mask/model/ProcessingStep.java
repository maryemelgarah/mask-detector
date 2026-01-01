package com.detector.mask.model;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

@Data
@Builder
@AllArgsConstructor
@NoArgsConstructor
public class ProcessingStep {
    private int stepNumber;
    private String title;
    private String description;
    private String imageBase64;
}