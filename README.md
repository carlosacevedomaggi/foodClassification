## Training a classification model using the Food101 dataset from PyTorch

### Architecture:

Used 2 convolutional layers and 2 fully connected layers, and fine-tuned for the best validation accuracy.

### 1st training session:

After setting the initial parameters for the layers, I set the learning rate to 0.01, achieving almost 14% validation accuracy (see first_run_logs.png and Training_curves1.png for results).

### 2nd training session:

I added a scheduler with gamma set to 0.1 and a step size of 7. I also increased the learning rate to 0.01. These changes seemed to increase the validation accuracy and reduce the loss by a considerable amount (see second_run_logs.png and Training_curves2.png for results).

### 3rd training session:

I ket the same LR, Epoch, and step size of the scheduler. I did change the resize transformation on line 61 and 68. I also change the vallue in the FC1 layer accordingly. the results demonstrated a improvement by reduncing the loss values (as seen on the corresponding .png files).

### Saving and testing the results:

In the second and subsequent training sessions, I added torch.save() to enable saving the weights and testing inference. I wrote a script, Model_test.py, to load the model, provide the image path, and test the trained models.

##CURRENT food101_model.pth IS THE THIRD RUN


