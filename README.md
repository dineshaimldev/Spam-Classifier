# Spam vs Ham Message Classification

## Overview
This project is a simple Machine Learning model that classifies messages as **Spam** or **Ham (Not Spam)** using text preprocessing and Naive Bayes algorithm.

## Objective
To detect whether a given message is spam or normal message automatically using machine learning.

## Technologies Used
- Python
- Scikit-learn
- CountVectorizer (Text Processing)
- Naive Bayes Classifier

## How It Works
1. Text messages are converted into numerical format using Bag of Words.
2. Dataset is split into training and testing data.
3. Naive Bayes model is trained on the data.
4. Model predicts whether a new message is spam or ham.

## Model Used
- Multinomial Naive Bayes

## Input Example
"Congratulations! You won a lottery"

## Output Example
Spam or Ham

## Result
The model successfully classifies messages based on word patterns learned from training data.

## Conclusion
This project demonstrates a basic and effective approach to spam detection using machine learning.
