import io
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats
from scipy.fft import fft, fftfreq
#from stockwell import st
from scipy.signal import hilbert
df = pd.read_csv("D:\Combined Data.csv", header=None)
FEATURES = ['MIN','Power_spectrum','Amp','Energy','Envelope','MEAN','RMS','VAR','STD','POWER','PEAK','P2P','CREST FACTOR','SKEW','KURTOSIS','FF']
Freq_Features =['Total_Power','Peak_Power','MEAN_f','VAR_f','PEAK_f','SKEW_f','KURTOSIS_f']
#def features_extraction(df):

Max=[];Min=[];Power_spectrum=[];Amp=[];Energy=[];Envelope=[];Mean=[];Rms=[];Var=[];Std=[];Power=[];Peak=[];P2p=[];CrestFactor=[];Skew=[];Kurtosis=[];
FormFactor=[]

df_final=[]
for i in range(len(df)):
      X = df.iloc[i,:]
      X = X.values
        ## TIME DOMAIN ##
      Max.append(np.max(X))
      Min.append(np.min(X))
      Power_spectrum.append(np.abs(np.fft.fft(X)))
      Amp.append(np.max(np.abs(X)))
      Energy.append(np.sum(np.square(X)))
      Envelope.append(np.abs(hilbert(X)))
      Mean.append(np.mean(X))
      Rms.append(np.sqrt(np.mean(X**2)))
      Var.append(np.var(X))
      Std.append(np.std(X))
      Power.append(np.mean(X**2))
      Peak.append(np.max(np.abs(X)))
      P2p.append(np.ptp(X))
      CrestFactor.append(np.max(np.abs(X))/np.sqrt(np.mean(X**2)))
      Skew.append(stats.skew(X))
      Kurtosis.append(stats.kurtosis(X))
      FormFactor.append(np.sqrt(np.mean(X**2))/np.mean(X))
df_features= pd.DataFrame(columns=[Min,Mean,Rms,Var,Std,Power,Peak,P2p,CrestFactor,Skew,Kurtosis])
data={'Min': Min,' Max': Max}
d=pd.DataFrame(data)
df_features = pd.DataFrame(index = [FEATURES],
                                data = [Min,Power_spectrum,Amp,Energy,Envelope,Mean,Rms,Var,Std,Power,Peak,P2p,CrestFactor,Skew,Kurtosis,FormFactor
                                      ])
df_features=df_features.T
print(df_features)
df_final.append(df_features)
print(df_final)
df_f=pd.DataFrame(df_features)
#df_features.to_csv('pqd_new_features_9classes_noise20.csv', index=False)

    ## FREQ DOMAIN ##
total_power=[];peak_power=[];spectral_centroid=[];Sum_f=[];Mean_f=[];Var_f=[];Peak_f=[];Skew_f=[];Kurtosis_f=[]
spectrum = fft(X)
df_final_freq=[]
for i in range(len(df)):
    S=df.iloc[i,:]
    S = S.values
    S = np.abs(spectrum**2)/len(df)
    total_power.append(np.sum(S))
    peak_power.append(np.max(S))
    #spectral_centroid.append(np.sum(16000 * S) / total_power)
    #Max_f.append(np.max(S))
    Sum_f.append(np.sum(S))
    Mean_f.append(np.mean(S))
    Var_f.append(np.var(S))
    Peak_f.append(np.max(np.abs(S)))
    Skew_f.append(stats.skew(X))
    Kurtosis_f.append(stats.kurtosis(X))

df_features_freq = pd.DataFrame(index = [Freq_Features],
                                data = [total_power,peak_power,Mean_f,Var_f,Peak_f,Skew_f,Kurtosis_f,
                                        ])
df_features_freq=df_features_freq.T
 #df_final_freq.append(df_features_freq)
print(df_final_freq)
df_final_freq.append(df_features_freq)
df_f=pd.DataFrame(df_features_freq)
      #df_f.to_csv('pqd_freq_features_9classes_noise20.csv', index=False)
