import torch
import torch_geometric
from torch_geometric.data import Data,Batch
from torch_geometric.loader import DataLoader
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool,TransformerConv,global_add_pool#,GCNConv
from torch.nn import Linear, BatchNorm1d, ModuleList
from torch_geometric.nn.norm import BatchNorm
from torch_geometric.utils import to_dense_batch
from graph_dataset_twa import GraphDataset
# from new_graph_dataset import GraphDataset
# from graph_dataset import GraphDataset
from torch.utils.tensorboard import SummaryWriter
import datetime
import torch.optim.lr_scheduler as lr_scheduler
from sklearn.metrics import roc_auc_score
# from sklearn.metrics import roc_curve
# from sklearn.metrics import auc
from sklearn.metrics import accuracy_score
# from torch.autograd import profiler
import os
import numpy.random as rnd
import numpy as np
base_path = os.environ.get('DIRECTORY_PATH')

NORMALIZED_WEIGHTS = torch.tensor([ #These take into account that weights*events need to be 1 for both twa and tta
    0.002613636364,
    0.006388888889,
    0.002615575,
    0.03994067,
    0.006585365854,
    0.01588235294
    ]).cuda()
signal_labels = torch.tensor([0,1,4,5]).cuda()

training_weights_1bjet = torch.tensor([ #These are attempts
    0.002551898,
    0.006451334,
    0.002502833,
    0.040913069,
    0.006717877,
    0.015750115
]).cuda()

training_weights_2bjet= torch.tensor([ #These are attempts
    0.003009914,
    0.008382632,
    0.002811598,
    0.038249967,
    0.005734819,
    0.011660309

]).cuda()
TRAINING_WEIGHTS = torch.tensor([
    # 1,
    # 1e-5,
    # 1,
    # 1,
    # 1e-5,
    # 0.033894
    0.002613636364,
    0.006388888889,
    0.002615575,
    0.03994067,
    0.006585365854,
    0.01588235294



]).cuda()

AUX_WEIGHT = 0.5 #Right now, because of the weights, the aux_loss is ~1/100 of the loss

def get_events(dataset,label):
    events = []
    indices = []
    while len(events) < 50:
        x = rnd.randint(0,len(dataset))
        ds = dataset[x]
        ds = ds[ds.y==label]
        if len(ds) == 0:
            continue
        y = rnd.randint(0,len(ds))
        if (x,y) not in indices:
            indices.append((x,y))
            events.append(ds[y])
    return Batch.from_data_list(events)

def draw_evaluation_plots(plots):
    colors = ['tab:blue','tab:orange','tab:green','tab:red']
    labels = ['train signal','train background','test signal','test background']
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    handlers = []

    for plot,color,label in zip(plots,colors,labels):
        plot = np.array(plot)
        for i in range(plot.shape[1]):
            new_plot=plot[:,i]
            ax.plot(new_plot,color=color,linestyle='-')
        handlers.append(plt.Line2D([0], [0], color=color, lw=2, label=label))
    ax.legend(handles=handlers)
    fig.savefig(f'{base_path}/Plots/evaluation_plots.png')
            
    

def train(model, optimizer, loader,criterion):
    model.train()
    loss_all = 0
    predictions = []
    labels = [] 
    iteration = 0
    # with profiler.profile(record_shapes=True,use_cuda=True if torch.cuda.is_available() else False) as prof:
    #     with profiler.record_function("model_inference"):
    total_weights = []
    for data in loader:
        if torch.cuda.is_available():
            # data = data.cuda()
            data = data.to('cuda',non_blocking=True)
        iteration += 1
        optimizer.zero_grad()
        label = data.y
        if not model.intermediate_prediction:
            out = model(data.x, data.edge_index, data.edge_attr, data.global_attr, data.batch).squeeze(-1)
        else:
            out,aux_out = model(data.x, data.edge_index, data.edge_attr, data.global_attr, data.batch)
            out = out.squeeze(-1)
            aux_out = aux_out.squeeze(-1)
            aux_label = torch.where(label<3,torch.tensor(1.).cuda(),torch.tensor(0.).cuda())
        real_label = torch.where(torch.isin(label,signal_labels),torch.tensor(1.).cuda(),torch.tensor(0.).cuda())
        weights = NORMALIZED_WEIGHTS[label.int()]
        # one_bjet = global_add_pool(data.x,data.batch)[:,-1] == 1
        # weights_for_training = torch.where(one_bjet,training_weights_1bjet[label.int()],5.*training_weights_2bjet[label.int()])
        weights_for_training = TRAINING_WEIGHTS[label.int()]
        loss = criterion(out, real_label,weight=weights_for_training)
        if model.intermediate_prediction:
            loss += AUX_WEIGHT*criterion(aux_out,aux_label,weight=weights)
        loss.backward()
        loss_all += data.num_graphs * loss.item()
        optimizer.step()
        # predictions += torch.sigmoid(out).tolist()
        predictions += out.tolist()
        labels += real_label.tolist()
        total_weights += weights.tolist()
    accuracy = accuracy_score(labels, [1 if p > 0.5 else 0 for p in predictions],sample_weight=total_weights)
    auc_score = roc_auc_score(labels, predictions,sample_weight=total_weights)
    # print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))

    return accuracy, auc_score, loss_all / len(loader)

def test(model,criterion,loader):
    model.eval()
    predictions = []
    labels = []
    loss_all = 0
    total_weights = []
    with torch.no_grad():
        for data in loader:
            if torch.cuda.is_available():
                # data = data.cuda()
                data = data.to('cuda',non_blocking=True)
            if not model.intermediate_prediction:
                out = model(data.x, data.edge_index, data.edge_attr, data.global_attr, data.batch).squeeze(-1)
            else:
                out,_ = model(data.x, data.edge_index, data.edge_attr, data.global_attr, data.batch)
                out = out.squeeze(-1)
            label = data.y
            real_label = torch.where(torch.isin(label,signal_labels),torch.tensor(1.).cuda(),torch.tensor(0.).cuda())
            weights = NORMALIZED_WEIGHTS[label.int()]
            loss = criterion(out, real_label,weight=weights)
            loss_all += data.num_graphs * loss.item()
            # predictions += torch.sigmoid(out).tolist()
            predictions += out.tolist()
            labels += real_label.tolist()
            total_weights += weights.tolist()
    accuracy = accuracy_score(labels, [1 if p > 0.5 else 0 for p in predictions],sample_weight=total_weights)
    auc_score = roc_auc_score(labels, predictions,sample_weight=total_weights)
    loss_all = loss_all / len(loader)
    return accuracy,auc_score,loss_all

def logger(writer,accuracy,auc,loss,acc_test,auc_test,loss_test, epoch):
    writer.add_scalar('Accuracy/train', accuracy, epoch)
    writer.add_scalar('AUC/train', auc, epoch)
    writer.add_scalar('Loss/train', loss, epoch)
    writer.add_scalar('Accuracy/test', acc_test, epoch)
    writer.add_scalar('AUC/test', auc_test, epoch)
    writer.add_scalar('Loss/test', loss_test, epoch)



class GNN(torch.nn.Module):
    def __init__(self, n_global,n_node_features,n_heads,hidden_channels,n_transf,n_lin,hidden_channel_lin,n_edge_features=4,two_branches=False,intermediate_prediction=False):
        super().__init__()
        self.two_branches = two_branches
        self.intermediate_prediction = intermediate_prediction


        self.batch_global = BatchNorm1d(n_global)
        self.batch_node = BatchNorm(n_node_features)
        self.batch_edge = BatchNorm(n_edge_features)

        self.transfs = ModuleList([TransformerConv(n_node_features, hidden_channels,dropout=0.1,heads=n_heads,edge_dim=n_edge_features)] + [TransformerConv(n_heads*hidden_channels, hidden_channels,dropout=0.1,heads=n_heads) for i in range(n_transf-1)])
        self.batch_convs = ModuleList([BatchNorm(n_heads*hidden_channels) for i in range(n_transf)])
        self.propags = ModuleList([Linear(n_node_features, n_heads*hidden_channels) for i in range(n_transf)])
        
        self.lin_global = Linear(n_global, n_global)
        self.batch_glob1 = BatchNorm1d(n_global)
        
        if self.intermediate_prediction:
            self.lin_intermediate = Linear(n_heads*hidden_channels+n_global, 1)
            n_global += 1
        self.lin1 = Linear(n_heads*hidden_channels+n_global, hidden_channel_lin)
        self.batch1 = BatchNorm1d(hidden_channel_lin)

        if self.two_branches:
            new_hidden_channels = int(hidden_channel_lin/2)
            self.linears1 = ModuleList([Linear(hidden_channel_lin, new_hidden_channels)] + [Linear(new_hidden_channels, new_hidden_channels) for i in range(n_lin-1)])
            self.batches1 = ModuleList([BatchNorm1d(new_hidden_channels) for i in range(n_lin)])
            self.lin_out1 = Linear(new_hidden_channels, 1)

            self.linears = ModuleList([Linear(hidden_channel_lin, new_hidden_channels)] + [Linear(new_hidden_channels, new_hidden_channels) for i in range(n_lin-1)])
            self.batches = ModuleList([BatchNorm1d(new_hidden_channels) for i in range(n_lin)])
            self.lin_out = Linear(new_hidden_channels, 1)
        else:
            self.linears = ModuleList([Linear(hidden_channel_lin, hidden_channel_lin) for i in range(n_lin)])
            self.batches = ModuleList([BatchNorm1d(hidden_channel_lin) for i in range(n_lin)])
            self.lin_out = Linear(hidden_channel_lin, 1)
        

    def forward(self, x, edge_index, edge_attributes,global_features, batch):
        # 1. Obtain node embeddings 

        nbjets = global_add_pool(x, batch)[:,-1]

        # indices = torch.arange(1,len(batch)).cuda()
        # true_indices = indices[(batch[1:] != batch[:-1])]
        # true_indices = true_indices + 3
        # true_indices = torch.cat([torch.tensor([3]).cuda(),true_indices])
        # x[true_indices] = self.batch_node.module.running_mean[0]

        # true_indices = torch.isin(edge_index[0],true_indices) | torch.isin(edge_index[1],true_indices)
        # edge_attributes[true_indices,:3] = self.batch_edge.module.running_mean[:3]
        global_features = global_features[:,:-1]

        x = self.batch_node(x)
        edge_attributes = self.batch_edge(edge_attributes)
        x0 = x
        for i in range(len(self.transfs)):
            if i ==0:
                x = self.transfs[i](x, edge_index,edge_attributes)
            else:
                x = self.transfs[i](x, edge_index)
            x = F.leaky_relu(x)
            x = self.batch_convs[i](x)
            x = self.propags[i](x0) + x

        x = global_mean_pool(x, batch)  # [batch_size, hidden_channels]

        # 3. Apply a final classifier
        global_features = self.batch_global(global_features)
        global_features = self.lin_global(global_features)
        global_features = F.leaky_relu(global_features)
        global_features = self.batch_glob1(global_features)
        x = torch.cat([x, global_features], dim=1)
        if self.intermediate_prediction:
            y = self.lin_intermediate(x)
            y = y.sigmoid()
            x = torch.cat([x,y],dim=1)
        x = self.lin1(x)
        x = F.leaky_relu(x)
        x = self.batch1(x)
        if self.two_branches:
            x1 = x
            for i in range(len(self.linears1)):
                x1 = self.linears1[i](x1)
                x1 = F.leaky_relu(x1)
                x1 = self.batches1[i](x1)
                if i < len(self.linears1)-1:
                    x1 = F.dropout(x1, p=0.1, training=self.training)
            x1 = self.lin_out1(x1)
        for i in range(len(self.linears)):
            x = self.linears[i](x)
            x = F.leaky_relu(x)
            x = self.batches[i](x)
            if i < len(self.linears)-1:
                x = F.dropout(x, p=0.1, training=self.training)
        x = self.lin_out(x)

        if self.two_branches:
            x = torch.where(nbjets == 1,x1.squeeze(-1),x.squeeze(-1)).unsqueeze(-1)

        # x = torch.sigmoid(x)
        if self.intermediate_prediction:
            return x.sigmoid(),y
        else:
            return x.sigmoid()

def main(is_odd=None):
    if base_path == '/home/mmormile/multiclass_twa':
        if is_odd:
            print("######################## I am doing ODD ##############################")
            dataset = GraphDataset(root='/local/scratch/ssd/mmormile/graph_dataset_new/odd')
            odd_string = '_odd'
        else:
            print("######################## I am doing EVEN ##############################")
            dataset = GraphDataset(root='/local/scratch/ssd/mmormile/graph_dataset_new/even')
            odd_string = '_even'
    else:
        dataset = GraphDataset(root=f'{base_path}/graph_dataset_twa')
    batch_size = 1
    pin_memory = False
    n_workers = 4
    if torch.cuda.is_available():
        pin_memory = True
    # if is_odd is None:
    #     odd_string = ''
    #     train_size = int(0.8 * len(dataset))
    #     dataset_train = dataset[:train_size]
    #     dataset_test = dataset[train_size:]
    # elif is_odd == True:
    #     dataset_train = dataset[1:]
    #     dataset_test = dataset[::2]
    #     odd_string = '_odd'
    #     print("######################## I am doing ODD ##############################")
    # elif is_odd == False:
    #     dataset_train = dataset[::2]
    #     dataset_test = dataset[1::2]
    #     odd_string = '_even'
    #     print("######################## I am doing EVEN ##############################")
    train_size = int(0.8 * len(dataset))

    loader_train = DataLoader(dataset[:train_size], batch_size=batch_size, shuffle=True, pin_memory=pin_memory,num_workers=n_workers)
    loader_test = DataLoader(dataset[train_size:], batch_size=batch_size, shuffle=True, pin_memory=pin_memory,num_workers=n_workers)
    
    outputs = {}

    # Hook function
    def hook_fn(module, input, output):
        outputs[module] = output


    # dataset = GraphDataset(root='/afs/desy.de/user/m/mmormile/nfs/multiclass_twa/graph_dataset')
    # model = GNN(hidden_channels=32,n_global=7,n_node_features=6,n_heads=3,n_transf=2,n_lin=5,hidden_channel_lin=64,two_branches=False,intermediate_prediction=True)
    model = GNN(hidden_channels=32,n_global=6,n_node_features=6,n_heads=3,n_transf=2,n_lin=5,hidden_channel_lin=64,two_branches=False,intermediate_prediction=True)
    for layer in model.children():
        layer.register_forward_hook(hook_fn)
    if torch.cuda.is_available():
        model = model.cuda()
    # len_dataset = len(dataset)
    # train_size = int(0.8 * len_dataset)
    # loader_train = DataLoader(dataset[:100], batch_size=1, shuffle=True)
    # loader_test = DataLoader(dataset[100:123], batch_size=1, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    criterion = F.binary_cross_entropy
    #signal/total 51460/474005 atmost 2 jets
    #signal (label 0)/total  374626/533972 for nlo signal


    # Define the number of epochs and the warmup period
    # epochs = 3000
    # epochs = 2
    # warmup_epochs = 50

    # Define the learning rate schedule
    # def lr_lambda(epoch):
    #     if epoch < warmup_epochs:
    #         return (epoch + 1)
    #     else:
    #         return 1

    # scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=10, verbose=True,cooldown=5,min_lr=1e-6)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.3, patience=10, verbose=True,cooldown=10,min_lr=1e-6)

    log_dir = f"{base_path}/Logs/Fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + odd_string
    writer = SummaryWriter(log_dir)

    epochs = 3000
    patience = 100
    best_loss = 100000
    best_epoch = 0
    early_stopping_warmup = 50
    for epoch in range(epochs):
        accuracy_train, auc_score_train, loss_all_train = train(model, optimizer, loader_train,criterion)
        accuracy_test,auc_score_test,loss_all_test = test(model,criterion,loader_test)
        logger(writer,accuracy_train,auc_score_train,loss_all_train,accuracy_test,auc_score_test,loss_all_test,epoch)
        writer.add_scalar('LR',optimizer.param_groups[0]["lr"],epoch)
        print('================================================')
        print('Epoch: {:03d}'.format(epoch))
        print('Accuracy (train): {:.5f}'.format(accuracy_train))
        print('AUC (train): {:.5f}'.format(auc_score_train))
        print('Loss (train): {:.5f}'.format(loss_all_train))
        print('Accuracy (test): {:.5f}'.format(accuracy_test))
        print('AUC (test): {:.5f}'.format(auc_score_test))
        print('Loss (test): {:.5f}'.format(loss_all_test))
        print('LR: {:.0E}'.format(optimizer.param_groups[0]["lr"]))
        ####EARLY STOPPING
        if loss_all_test < best_loss:
            best_loss = loss_all_test
            best_epoch = epoch
            torch.save(model.state_dict(), f'{base_path}/Models/best_model_twa{odd_string}.pt')
        if epoch > early_stopping_warmup and epoch - best_epoch > patience:
            break
        ####
        # Update the learning rate
        scheduler.step(loss_all_test)

    writer.flush()
    writer.close()

if __name__ == '__main__':
    import sys
    is_odd = None
    if len(sys.argv) > 1:
        if sys.argv[1] == 'odd':
            is_odd = True
        elif sys.argv[1] == 'even':
            is_odd = False
    main(is_odd)