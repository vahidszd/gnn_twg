from pepper import HDF5File
import awkward as ak
import pandas as pd
import os
from dask_jobqueue import HTCondorCluster
from dask.distributed import Client, wait
import distributed
distributed.nanny.environ = 0

PATH = '/nfs/dust/cms/user/mmormile/multiclass_twa/Dataset_{}_twa/{}'
OUT_PATH = '/nfs/dust/cms/user/mmormile/multiclass_twa/Dataset_filtered/{}/{}'

def run_filter(path,dataset,file,year):
    # Open the file
    print('Opening file:',path,file)
    opened = HDF5File(f'{path}/{file}','r')
    events = opened['events'][opened['weight'] > 0]
    events = events[events['SR'] & events['atleast1p'] & events['outz']]
    if 'TTTo2L' in dataset:
        events = events[events['ttphoton']]
    for i in range(2):
        events_to_save = events[events['event']%2==i]
        ak.to_parquet(events_to_save,OUT_PATH.format(oddities[i],dataset) + f'/file_{year}_{file[:-3]}.parquet')
        del events_to_save
    print('Done with file:',path,file)
    return 'Done'


if __name__=='__main__':
    years = ['2016pre','2016post','2017','2018']
    datasets = [
                'ST_TWGToLL_DR1_TuneCP5_13TeV-amcatnlo-pythia8',
                'ST_TWGToLL_DR2_TuneCP5_13TeV-amcatnlo-pythia8',
                'TTGJets_Dilepton_TuneCP5_13TeV-amcatnloFXFX-madspin-pythia8',
                # 'TTTo2L2Nu_TuneCP5_13TeV-powheg-pythia8',
                'TW-DR1_PhotonGenFilter_TuneCP5_13TeV-amcatnlo-pythia8',
                'TW-DR2_PhotonGenFilter_TuneCP5_13TeV-amcatnlo-pythia8',
                ]

    cluster = HTCondorCluster(
    cores=1,                # The number of cores you want
    log_directory='Condor_logs',   # Directory for job logs
    memory='2GB',            # Amount of memory to ask for
    disk='2GB',              # Amount of disk space to ask for
    job_script_prologue=['source ~/.bashrc', 'conda activate env_pepper','export PYTHONNOUSERSITE=1','export PYTHONPATH=/nfs/dust/cms/user/mmormile/multiclass_twa']
    # Specify any additional condor submission options here
        )
    cluster.adapt(minimum_jobs=1,maximum_jobs=50)
    client = Client(cluster)
    futures = []
    # for year in years:
    #     for dataset in datasets:
    #         # run_filter(year,dataset)
    #         futures.append(client.submit(run_filter,year,dataset))
    
    # wait(futures)
    for year in years:
        for dataset in datasets:
            oddities = ['even','odd']
            for oddity in oddities:
                if not os.path.exists(OUT_PATH.format(oddity,dataset)):
                    os.makedirs(OUT_PATH.format(oddity,dataset))
            path = PATH.format(year,dataset)
            for file in os.listdir(path):
                # run_filter(path,dataset,file)
                futures.append(client.submit(run_filter,path,dataset,file,year))
    wait(futures)




