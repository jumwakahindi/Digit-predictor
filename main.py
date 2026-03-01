import tensorflow as tf 
from tensorflow.keras import layers,models
import matplotlib.pyplot as plt 
#load the data
(x_train,y_train),(x_test,y_test)=tf.keras.datasets.mist.load_data()
#normalization-ensure the images are converted to pixels
x_train=x_train/255.0
x_test=x_test/255.0 
#build the algorithm
model=models.sequential([
    #first layer of the algorithm
    layers.Flatten(input_shape=(28,28)),
    #second layer
    layers.Dense(128,activation='relu'),
    #final layer-output layer
    layers.Dense(10,activation='softmax')
])
#compile the model
model.compile(
    optimizer='adam',
    loss='spares_categorical_crossentropy',
    metrics=['accuracy']
)
#train model
model.fit(x_train,y_train,epochs=5)
#evaluate the model
test_loss,test_acc=model.evaluate(x_test,y_test)
print('Test Accuracy:',test_acc)
#make predictions
predictions=model.predict(x_test)
#Display the first digit the algorithm predicted
plt.imshow(x_test[0],cmap=plt.cm.binary)
plt.title("predicted digit")
plt.show()