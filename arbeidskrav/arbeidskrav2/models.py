from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

def svm_model(X_train, X_test, y_train, y_test, C=1.0, kernel="linear", random_state=42):

	SVM_classifier = SVC(C=C, kernel=kernel, random_state=random_state)
	SVM_pipeline = make_pipeline(
						SimpleImputer(strategy="median"),
						StandardScaler(),
						SVM_classifier)
	
	SVM_pipeline.fit(X_train, y_train)
	y_predict = SVM_pipeline.predict(X_test)	

	report = classification_report(y_test, y_predict, output_dict=False)	
	
	return y_predict, report
	
def decision_tree_model(X_train, X_test, y_train, y_test, max_depth, random_state):
	
	tree_classifier = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
	tree_pipeline = make_pipeline(
					SimpleImputer(strategy="median"),
					tree_classifier)
					
	tree_pipeline.fit(X_train, y_train)
	y_predict = tree_pipeline.predict(X_test, check_input=True)
	
	report = classification_report(y_test, y_predict, output_dict=False)
	
	return y_predict, report
	
	
	
def K_nearest_neighbors(X_train, X_test, y_train, y_test, n_neighbors=3):
	knn_classifier = KNeighborsClassifier(n_neighbors=n_neighbors)
	knn_pipeline = make_pipeline(
					SimpleImputer(strategy="median"),
					StandardScaler(),
					knn_classifier)
	
	knn_pipeline.fit(X_train, y_train)
	
	y_predict = knn_pipeline.predict(X_test)
	report = classification_report(y_test, y_predict, output_dict=False)
	
	return y_predict, report
	
