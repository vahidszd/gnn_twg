The datasets prouced by the processor_tWa.py in the analysis folder, by defining the eventdir variable.
Then filter_dataset.py is used to obtain only the events in the Signal Regions, and split it in odd and even.
sum_datasets.py creates files of 4096 events
make_raw.py creates the raw dataset for the GraphDataset class
In make_raw.py, batches is the total number of batches created with sum_datasets.py
The output of make_raw.py needs to be in Dataset/odd/raw and Dataset/even/raw
graph_dataset_twa.py needs to be imported to have the GraphDataset class in the training, and evaluation

training.py performs the training of the model. The nominal model is the one found in the analysis folder.

gnn_eval.ipynb is used to evaluate the model.