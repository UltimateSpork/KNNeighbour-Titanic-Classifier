import pandas
import matplotlib.pyplot as plt
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier


def main():

    dfTrain = pandas.read_csv("train.csv")
    dfTrain = dfTrain.dropna()

    d = {'male':0 , 'female':1}
    dfTrain['Sex'] = dfTrain['Sex'].map(d)
    c = {'S':0, 'C': 1, 'Q':2}
    dfTrain['Embarked'] = dfTrain['Embarked'].map(c)

    features = ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked']

    X = dfTrain[features]
    Y = dfTrain['Survived']

    xTrain, xTest, yTrain, yTest = train_test_split(X,Y,test_size = 0.25, random_state = 22)

    # Scaling the data for KNN
    scaler = StandardScaler()
    xScaled = scaler.fit_transform(xTrain)
    xScaledTest = scaler.transform(xTest)

    knn = KNeighborsClassifier(n_neighbors=1)
    knn.fit(xScaled,yTrain)

    knnPreds = knn.predict(xScaledTest)
    accuracyScore = accuracy_score(y_true = yTest, y_pred = knnPreds)
    print(f"Accuracy Score: {accuracyScore:.2f}")
    print("Success!\n")
    confusion_matrix = metrics.confusion_matrix(yTest,knnPreds)
    cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix = confusion_matrix, display_labels = [0,1])

    cm_display.plot()
    plt.show()


if __name__ == "__main__":
    main()

