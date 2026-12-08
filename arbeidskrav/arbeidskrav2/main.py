import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report
from sklearn.svm import SVC

from models import svm_model
from models import decision_tree_model
from subplot import create_subplots

def main():
	# Create new folder 
	PATH = "figures"
	if not os.path.exists(PATH):
		os.mkdir(PATH)
	
	# Load dataset
	df = pd.read_csv("diabetes_dataset.csv")
	
	# Columns with invalid(zero) value
	invalid_zero_columns = ["Glucose", "BMI","BloodPressure", "SkinThickness", "Insulin"]
	
	# Replace zero values with NaN
	df[invalid_zero_columns] = df[invalid_zero_columns].replace(0, np.nan)
	
	# Create subplots
	#create_subplots(df, PATH=PATH)
	
	columns = list(df)
	target = columns.pop()
	
	# Make data and target
	X = df[columns]
	y = df[target]
	
	# Divide data into training and test data
	X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)	
	
	# SVM
	y_predict_SVM, report_SVM = svm_model(X_train, X_test, y_train, y_test, random_state=42)
	
	# Decision tree
	y_predict_tree, report_tree = decision_tree_model(X_train, X_test, y_train, y_test, max_depth=6, random_state=42)
	
	# K nearest neighbors
	#y_predict_knn, report_knn = K_nearest_neighbors(X_train, X_test, y_train, y_test, n_neighbors=3)
	
	# Create confusion matrix SVM
	cm_SVM = confusion_matrix(y_test, y_predict_SVM)
	disp_SVM = ConfusionMatrixDisplay(confusion_matrix=cm_SVM)
	disp_SVM.plot()
	plt.title("Support Vector Machine", fontsize=20)
	plt.savefig(os.path.join(PATH, "confusion_matrix_SVM.png"))
	
	# Create confusion matrix decision tree
	cm_tree = confusion_matrix(y_test, y_predict_tree)
	disp_tree = ConfusionMatrixDisplay(confusion_matrix=cm_tree)
	disp_tree.plot()
	plt.title("Decision Tree", fontsize=20)
	plt.savefig(os.path.join(PATH, "confusion_matrix_tree.png"))
	
	#plt.show()
	
	# Results
	print("======================================================")	
	print("                  Results              ")
	print("======================================================")	
	print("---------------Support Vector Classifier--------------")
	print("======================================================")
	print(report_SVM)
	print("======================================================")
	print("---------------Decision Tree Classifier---------------")
	print("======================================================")
	print(report_tree)
	print("======================================================")
	
	
if __name__=="__main__":
	main()
