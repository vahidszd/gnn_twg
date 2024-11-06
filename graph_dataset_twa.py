import os.path as osp
from random import shuffle
import torch
from torch_geometric.data import Dataset, Data, Batch
import awkward as ak
import math
from coffea.nanoevents.methods import vector
ak.behavior.update(vector.behavior)
import numpy as np
import os

class GraphDataset(Dataset):
    def __init__(self, root,  transform=None, pre_transform=None):
        super(GraphDataset, self).__init__(root, transform, pre_transform)


    @property
    def raw_file_names(self):
        return list(os.listdir(self.raw_dir))

    @property
    def processed_file_names(self):
        return list(os.listdir(self.processed_dir))

    def process(self):
        raw_idx = 0 
        processed_idx = 0
        for raw_path in self.raw_paths:
            array = ak.from_parquet(raw_path)
            array = self.graph_making(array)
            shuffle(array)
            data = Batch.from_data_list(array)
            torch.save(data, osp.join(self.processed_dir, 'data_{}.pt'.format(processed_idx)))
            processed_idx += 1
            # lenght = len(array)
            # my_step = 10000
            # for i in range(math.ceil(lenght/my_step)+1):
            #     if len(array) > my_step:
            #         data = array[:my_step]
            #         array = array[my_step:]
            #         data_odd = data[data['event']%2==1]
            #         data_even = data[data['event']%2==0]
            #         # data = self.graph_making(data)
            #         data_odd = self.graph_making(data_odd)
            #         data_even = self.graph_making(data_even)
            #     else:
            #         # data = self.graph_making(array)
            #         data_odd = self.graph_making(array[array['event']%2==1])
            #         data_even = self.graph_making(array[array['event']%2==0])
            #     # shuffle(data)
            #     # data = Batch.from_data_list(data)
            #     shuffle(data_odd)
            #     data_odd = Batch.from_data_list(data_odd)
            #     shuffle(data_even)
            #     data_even = Batch.from_data_list(data_even)
            #     torch.save(data_even, osp.join(self.processed_dir, 'data_{}.pt'.format(processed_idx)))
            #     torch.save(data_odd, osp.join(self.processed_dir, 'data_{}.pt'.format(processed_idx+1)))
                # processed_idx += 1

    @staticmethod
    def graph_making(array,for_eval=False):

        jets = ak.Array(array['Jet'],with_name='PtEtaPhiMLorentzVector')
        leptons = ak.Array(array['Lepton'],with_name='PtEtaPhiMLorentzVector')
        photon = ak.Array(array['Photon'],with_name='PtEtaPhiMLorentzVector')[:,0]
        met = array['MET']
        mllg = array['mllg']
        em = array['em']
        nloose = ak.num(array['LooseJet'])
        # loose_jets = ak.Array(array['LooseJet'],with_name='PtEtaPhiMLorentzVector')
        # ee = array['ee']
        jet_total = {}
        jet_total['x'] = ak.sum(jets.x,axis=1)
        jet_total['y'] = ak.sum(jets.y,axis=1)
        jet_total['z'] = ak.sum(jets.z,axis=1)
        jet_total['t'] = ak.sum(jets.energy,axis=1)
        jet_total = ak.zip(jet_total,with_name='LorentzVector')
        m_tot = (jet_total + photon + leptons[:,0] + leptons[:,1]).mass
        centrality = (jet_total + photon + leptons[:,0] + leptons[:,1]).pt / (jet_total + photon + leptons[:,0] + leptons[:,1]).energy
        if not for_eval: y = torch.tensor(ak.to_numpy(array['label']),dtype=torch.float)
        else: y = torch.tensor(ak.to_numpy(array['em']),dtype=torch.float) #This is a placeholder for when using the dnn in the analysis and the label is not used
        max_jets = ak.max(ak.num(jets))
        # max_jets = 3
        jets = ak.pad_none(jets, max_jets)
        # max_loose = ak.max(ak.num(loose_jets))
        # max_loose = 1
        # loose_jets = ak.pad_none(loose_jets, max_loose)
        part_list = [photon,leptons[:,0],leptons[:,1]] + [jets[:,i] for i in range(max_jets)]# + [loose_jets[:,i] for i in range(max_loose)]
        part_list_arr = []
        for index,plist in enumerate(part_list):
            plist_arr = []
            for part in plist:
                #feat_arr is in the form [pt,eta,is_pho,is_lep,is_jet,is_bjet,is_loose]
                try: feat_arr = [ak.to_numpy(part.pt),ak.to_numpy(part.eta)]
                except AttributeError:
                    plist_arr.append([None,None,None,None,None,None]) #THIS IS A PLACEHOLDER FOR THE NONE
                    continue
                if index == 0: feat_arr += [1,0,0,0] #PHOTON
                elif index < 3: feat_arr += [0,1,0,0] #LEPTON
                elif index < 3+max_jets: #JET
                    if part.btagged:
                        feat_arr += [0,0,1,1]
                    else:
                        feat_arr += [0,0,1,0]
                plist_arr.append(feat_arr)
            part_list_arr.append(plist_arr)
        node_features = np.transpose(np.array(part_list_arr),(1,0,2))
        edge_links_list = [[i,j] for i in range(node_features.shape[1]) for j in range(node_features.shape[1]) if (i != j)]
        edge_links = torch.transpose(torch.tensor([edge_links_list]).repeat(len(node_features),1,1),1,2)
        edge_link_arr = []
        for i,j in edge_links_list:
            feat_array = []
            feat_array.append((part_list[i] + part_list[j]).mass)
            feat_array.append((part_list[i] + part_list[j]).pt)
            feat_array.append((part_list[i] + part_list[j]).eta)
            feat_array.append(part_list[i].delta_r(part_list[j]))
            # feat_array.append((part_list[i].pt - part_list[j].pt)/part_list[i].pt)
            edge_link_arr.append(feat_array)
        edge_features = ak.to_numpy(ak.where(ak.is_none(ak.Array(edge_link_arr),axis=-1),np.nan,ak.Array(edge_link_arr)))
        edge_features = np.transpose(edge_features,(2,0,1))
        # global_feat = torch.transpose(torch.transpose(torch.tensor([[nloose,mllg,em,m_tot,centrality,met.pt,met.phi]],dtype=torch.float),0,1),0,2)
        global_feat = torch.transpose(torch.transpose(torch.tensor([[nloose,mllg,em,m_tot,centrality,met.pt]],dtype=torch.float),0,1),0,2)
        dataset = []
        for node,edge_link,edge_feat,glo_feat,label in zip(node_features,edge_links,edge_features,global_feat,y):
            node_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(np.flatnonzero(~np.all(node == None, axis=1)))}
            node = np.array(node[~np.all(node==None,axis=-1)],dtype=float)
            node = torch.tensor(node,dtype=torch.float)
            edge_mask = ~np.all(np.isnan(edge_feat),axis=-1)
            edge_feat = np.array(edge_feat[edge_mask],dtype=float)
            edge_feat = torch.tensor(edge_feat,dtype=torch.float)
            edge_link = torch.tensor(np.vectorize(node_mapping.get)(np.array(edge_link)[:,edge_mask]))
            dataset.append(Data(x=node,edge_index=edge_link,edge_attr=edge_feat,global_attr=glo_feat,y=torch.tensor(label.clone().detach(),dtype=torch.float)))
        return dataset
    
    def len(self):
        return len(self.raw_file_names)
    
    def get(self, idx):
        data = torch.load(osp.join(self.processed_dir, 'data_{}.pt'.format(idx)))
        return data