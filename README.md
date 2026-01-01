# MaskGuard

MaskGuard est une application web intelligente de détection automatique du port du masque basée sur la vision par ordinateur.  
Le projet utilise OpenCV pour le traitement d’image et Spring Boot pour le backend web.

## Description

MaskGuard détecte les visages dans une image puis détermine si chaque personne porte correctement un masque de protection.  
L’algorithme repose sur :
- la détection faciale avec les classificateurs en cascade de Haar
- l’analyse colorimétrique dans l’espace HSV
- l’étude de la texture (variance) des régions du visage
- un système de scoring multicritères pour la prise de décision

L’application permet d’uploader une image et d’afficher les résultats de détection étape par étape via une interface web simple et intuitive.

## Fonctionnalités

- Upload d’images (JPG, PNG)
- Détection automatique des visages
- Analyse des régions du visage (front / zone masque)
- Détection du port du masque (MASK / NO MASK)
- Décision globale de conformité
- Visualisation détaillée des étapes du traitement

## Technologies utilisées

- Java 17
- Spring Boot 3.2
- OpenCV 4.8.0
- Haar Cascade Classifier
- HTML5 / CSS3
- Maven
- IntelliJ IDEA

## Architecture

- Frontend : HTML5 / CSS3
- Backend : Spring Boot (API REST)
- Traitement d’image : OpenCV
- Détection faciale : Haar Cascade

## Prérequis

- Java 17 ou supérieur
- Maven
- 2 Go de RAM minimum
- Navigateur web récent (Chrome, Firefox, Edge…)

## Installation et exécution

```bash
# Compilation
mvn clean package

# Exécution
java -jar target/mask-detector-1.0.0.jar
