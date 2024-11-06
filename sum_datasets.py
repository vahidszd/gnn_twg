import awkward as ak
import os

in_path = '/nfs/dust/cms/user/mmormile/multiclass_twa/Dataset_filtered/{}/{}'
out_path = '/nfs/dust/cms/user/mmormile/multiclass_twa/Dataset_summed/{}/{}'
events_per_file = 4096
datasets = [
            'ST_TWGToLL_DR1_TuneCP5_13TeV-amcatnlo-pythia8',
            'ST_TWGToLL_DR2_TuneCP5_13TeV-amcatnlo-pythia8',
            'TTGJets_Dilepton_TuneCP5_13TeV-amcatnloFXFX-madspin-pythia8',
            # 'TTTo2L2Nu_TuneCP5_13TeV-powheg-pythia8',
            'TW-DR1_PhotonGenFilter_TuneCP5_13TeV-amcatnlo-pythia8',
            'TW-DR2_PhotonGenFilter_TuneCP5_13TeV-amcatnlo-pythia8',
            ]

def sum_them(oddity, dataset):
    files = os.listdir(in_path.format(oddity,dataset))
    events_left = None
    file_num = 0
    for file in files:
        opened = ak.from_parquet(in_path.format(oddity,dataset) + '/' + file)
        if len(opened) == 0:
            continue
        if events_left is None or len(events_left) == 0:
            events_left = opened
            del opened
        else:
            events_left = ak.concatenate([events_left,opened],axis=0)
            del opened
        while len(events_left) > events_per_file:
            ak.to_parquet(events_left[:events_per_file],f'{out_path.format(oddity,dataset)}/file_{file_num}.parquet')
            file_num += 1
            events_left = events_left[events_per_file:]
    if len(events_left) > 0:
        ak.to_parquet(events_left,f'{out_path.format(oddity,dataset)}/file_{file_num}.parquet')
        del events_left
    return 'Done'
        


if __name__ == '__main__':
    for oddity in ['even','odd']:
        for dataset in datasets:
            if not os.path.exists(out_path.format(oddity,dataset)):
                os.makedirs(out_path.format(oddity,dataset))
            sum_them(oddity,dataset)
