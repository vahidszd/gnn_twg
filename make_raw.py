# import awkward as ak
import pandas as pd
import os

datasets = [
            'ST_TWGToLL_DR1_TuneCP5_13TeV-amcatnlo-pythia8',
            'ST_TWGToLL_DR2_TuneCP5_13TeV-amcatnlo-pythia8',
            # 'TTGJets_Dilepton_TuneCP5_13TeV-amcatnloFXFX-madspin-pythia8',
            # 'TTTo2L2Nu_TuneCP5_13TeV-powheg-pythia8',
            'TW-DR1_PhotonGenFilter_TuneCP5_13TeV-amcatnlo-pythia8',
            'TW-DR2_PhotonGenFilter_TuneCP5_13TeV-amcatnlo-pythia8',
            ]

# events_per_batch = [1073,500,1682,195,439,207] #This is 4096 divided by the number of batches (336) multipled by how many groups of 4096 are there
# batches = 336
# labels = 6
batches = 154
labels = 2
events_per_batch = [3670,426]
in_path = 'Dataset_summed/{}/{}'
# out_path = '/nfs/dust/cms/user/mmormile/multiclass_twa/Dataset_raw/{}'


for oddity in ['odd','even']:
    files = [list(map(lambda x: f'{in_path.format(oddity,dataset)}/{x}',os.listdir(in_path.format(oddity,dataset)))) for dataset in datasets]
    events = []
    for i in range(labels):
        # loaded = ak.from_parquet(files[i][0])
        # loaded = ak.with_field(loaded,i,where='label')
        loaded = pd.read_parquet(files[i][0])
        loaded['label'] = i
        events.append(loaded)
    opened_indices = [0 for i in range(labels)]
    to_save = None
    batch = 0
    while batch < batches:
        for i in range(labels):
            if len(events[i]) < events_per_batch[i] and opened_indices[i] != None:
                # loaded = ak.from_parquet(files[i][opened_indices[i]+1])
                # loaded = ak.with_field(loaded,i,where='label')
                # events[i] = ak.concatenate([events[i],loaded],axis=0)
                loaded = pd.read_parquet(files[i][opened_indices[i] + 1])
                loaded['label'] = i
                events[i] = pd.concat([events[i],loaded],axis=0)
                opened_indices[i] = opened_indices[i] + 1
                if opened_indices[i] == len(files[i])-1: opened_indices[i] = None
            if len(events[i]) > 0:
                if to_save is None:
                    to_save = events[i][:min(events_per_batch[i],len(events[i]))]
                else:
                    # to_save = ak.concatenate([to_save,events[i][:min(events_per_batch[i],len(events[i]))]],axis=0)
                    to_save = pd.concat([to_save,events[i][:min(events_per_batch[i],len(events[i]))]],axis=0)
                events[i] = events[i][min(events_per_batch[i],len(events[i])):]
        # ak.to_parquet(to_save,f'{out_path.format(oddity)}/file_{batch}.parquet')
        if not os.path.exists(out_path.format(oddity)):
            os.makedirs(out_path.format(oddity))
        to_save.to_parquet(f'{out_path.format(oddity)}/file_{batch}.parquet')
        batch += 1 
        to_save = None

        

        


