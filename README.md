AutoLAB:

It is a program created to help small organizations and businesses that are not tech savy perform Machine learning data analysis without having to know how to code or use AI. This is an offline program that automates the hassle of learning how to code to get clean and easy statistics on provided datasets.

How it works:

it works by taking a dataset from the user performing all the preprocessing on it (cleaning unwanted features and null values.) and providing a clean heatmap chart and a data distribution box chart.

Then the user can move over to the models tab where they can train and test models automatically thoroughly or not based on the datasets they have if the dataset is short fast mode (3 cross validation and small grid) is fine but for big datasets thorougly mode is recommended even if it takes more time. It trains the models test them and ranks each model based on their performance scores and even tells the user if a model is underfitting or overfitting. A small comparision graph is shown below with test scores and cross validation scores.

users can visit the "Report" tab to view the train vs test graphs in detail and the confusion matrix which tells the user how many times a model triggered false positives and how many times it was correct.

users can then go to "Predict" tab to perform predictions on their own new data once the models are trained and the users are given free will to swap between te given models of their own accord. 

Users can then go to "graph" tab which lets the user draw graphs on their data.

None of the data provided to the program is saved online or shared anywhere it is solely running on your system and you are in full control of it.


Requirements:

python
streamlit>=1.30
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
scipy>=1.10
matplotlib>=3.7
seaborn>=0.12
joblib>=1.3

Creator: Ibtihaj Khan, Roll# 068-24F-BsAI.
Sabih Asif, Roll# 100-24F-BsAI
Syed Muzammil Mehdi Abidi, Roll:072-AI-24F

