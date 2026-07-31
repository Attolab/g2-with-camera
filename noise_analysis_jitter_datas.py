# -*- coding: utf-8 -*-
"""
Created on Mon Jul 27 16:56:27 2026

@author: cotte

complete noise analysis of datas


"""

"""
PROGRAM PRESENTATION

I. READING OF THE DATA
    - get the link to the datas
    - put datas in python's memory
    - read description of all scans
    - plot camera mean signal

II. TIME ANALYSIS  
    - plot power spectral density
    - filtering of the power spectral density
    - plot g2 and spectrum with and without filtering
    
III. Class separation in time
    - separation into intervals
    - comparaison of spectra
    - comparaison of g2

IV. Class separation by position of max of intensity
    - single shot spectrum plots
    - separation into two classes
    - comparaison of spectra
    - comparaison of g2
    - comparaison of g2 2D maps
        a) normal one
        b) filterd map 1
        c) filterd map 2
        d) substraction between maps
    

    
"""

import numpy as np
import h5py
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from scipy.signal import welch, butter, filtfilt

#%% I. Read the data

file_path = r"D:\Dataset_20260619_004.h5"
file_path = r"D:\20260723\Dataset_20260723_006.h5" #003 or 006
f= h5py.File(file_path, "r")  # we say that f is an h5py file (open it in read mode)

#%% Getting the datas from the file N with reshaping

Nfile=0 # choose one of the scans 0,2,3,4,5,6. 1 is the camera noise 

file = {}
path = f"RawData/Scan{Nfile:03d}/Detector000/DataND/CH00/Data00"
file[Nfile] = f[path][:]

# gives Naq1 ans Nacq2 the number of acquisitions, Nl the number of lines and Np the number of pixels per line
[Naq1,Nl,Np,Naq2]= file[Nfile].shape

Naq = Naq1*Naq2 #total number of acquisitions
D = np.moveaxis(file[Nfile], 3, 1).reshape(Naq, Nl, Np) # now all data are in an array of size (Naq,Nl,Np)

#%% Read description of all Scans

import json

with h5py.File(file_path, "r") as f:
    for scan in f["RawData"]:
        grp = f[f"RawData/{scan}"]

        if "description" in grp.attrs:
            raw = grp.attrs["description"]
            txt = json.loads(raw.decode())["data"].strip("'")
            txt = txt.replace("\\n", " ")
            print(f"\n{scan}")
            print(txt) 


#%% plot camera mean signal

spectrum= np.mean(D,axis=0)

plt.figure()
plt.pcolormesh(spectrum)
plt.colorbar()
plt.xlabel("pixel number")
plt.ylabel("pixel line")
plt.title(f"mean number of counts on the camera for Scan00{Nfile}")
plt.show()


#%% II. Time fluctuation analysis (with welch based one Romain's code)

#%% plot power spectral density
line=5
Eaxis=np.arange(Np) # axis of number of pixels
f_between_aq = 1000 # Sampling frequency of the x time series. Defaults to 1.0
Start_D=0
End_D=Naq # put Naq to get all acquisition, Naq2 to have the first ones only
D_to_use=D[Start_D:End_D,line,:] # data to use

# function to get the power spectral density
frequencies, power_spectrum = welch(D_to_use.T, fs=f_between_aq)

plt.figure()
plt.clf()
plt.pcolormesh(Eaxis, frequencies, power_spectrum.T)
plt.colorbar()
plt.ylabel("Frequency (Hz)")
plt.xlabel("Pixel")
plt.title(f"Welch power spectral density, Scan00{Nfile}, line {line}")
plt.show()


#%% filtering of the power spectral density

line=5
Start_D=0
Eaxis=np.arange(Np) # axis of number of pixels
End_D=Naq # put Naq to get all acquisition, Naq2 to have the first ones only
D_to_use=D[Start_D:End_D,line,:] # data to use

# frequency band to remove:
lowcut = 98
highcut = 102

#Band Filter:
f_between_aq = 1000 # Sampling frequency of the x time series. Defaults to 1.0
nyquist = 0.5 * f_between_aq
low = lowcut / nyquist
high = highcut / nyquist

#4th-order Butterworth filter
b, a = butter(N=4, Wn=[low, high], btype='bandstop')
D_filtered = filtfilt(b, a, D_to_use, axis=0)


frequencies, power_spectrum_filtered = welch(D_filtered.T, fs=f_between_aq)

plt.figure()
plt.clf()
plt.pcolormesh(Eaxis, frequencies, power_spectrum_filtered.T)
plt.colorbar()
plt.ylabel("Frequency (Hz)")
plt.xlabel("Pixel")
plt.title(f"filtered Welch power spectral density \n frequencies removed between {lowcut} and {highcut} Hz")
plt.show()


#%% plot g2 and spectrum with and without temporal filtering

l1=5
l2=3

line1 = D[:, l1, :]
line2 = D[:, l2, :]
Amp1 = np.mean(line1, axis=0)
Amp2 = np.mean(line2, axis=0)
Amp12 = np.mean(line1 * line2, axis=0)
g2_0 = Amp12/Amp1/Amp2  #g2 calculation

line1_filter = filtfilt(b, a, D[:,l1,:], axis=0)
line2_filter = filtfilt(b, a, D[:,l2,:], axis=0)

Amp1 = np.mean(line1_filter, axis=0)
Amp2 = np.mean(line2_filter, axis=0)
Amp12 = np.mean(line1_filter * line2_filter, axis=0)
g2_1 = Amp12/Amp1/Amp2  #g2 calculation

#plot figure g2
plt.figure()
plt.plot(g2_0,'--',label='normal')
plt.plot(g2_1,'--',label='filtered')
plt.xlabel("pixel number")
plt.legend()
plt.ylabel(f"g2 Scan00{Nfile} between lines {l1}&{l2}")
plt.title(f"frequencies removed between {lowcut} and {highcut} Hz")
plt.show()

#plot figure spectrum
plt.figure()
plt.plot(np.mean(D[:, l1, :], axis=0),'-',label='normal')
plt.plot(np.mean(line1_filter, axis=0),'--',label='filtered')
plt.xlabel("pixel number")
plt.legend()
plt.ylabel(f"spectrum Scan00{Nfile} for line {l1}")
plt.title(f"frequencies removed between {lowcut} and {highcut} Hz")
plt.show()

#%%III. Class separation in time 

#%% Cut a file into slices of block size separated by step intervals


block_size = 3  # Size of blocks
step_interval = 10  # The total period in between blocks (block_size + skipped steps)
N_aq_tu=2000 # number of acquisitions to use


# creates 2 differents groups
indices1 = np.concatenate([np.arange(i, min(i + block_size, N_aq_tu)) for i in range(0, N_aq_tu, step_interval)])
indices2 = np.concatenate([np.arange(i + block_size, min(i + step_interval, N_aq_tu)) for i in range(0, N_aq_tu, step_interval)])

#%% plot the spectras for 2 different intervals

naq1 = 0 # which acquisition numbers do we work with
line = 5 # line to plot spectrum for

spectrum0= np.mean(D[:N_aq_tu,line,:],axis=0) # the "normal" one
spectrum1= np.mean(D[indices1,line,:],axis=0)
spectrum2= np.mean(D[indices2,line,:],axis=0)

plt.figure()
plt.plot(spectrum0,'.')
plt.plot(spectrum1)
plt.plot(spectrum2,'--')
plt.xlabel("pixel number")
plt.legend(["normal","slice 1","slice 2"])
plt.title(f"spectrum Scan00{Nfile}, line {line} for different temporal slices ({block_size}-{step_interval}) \n for shot from {0} to {N_aq_tu}")
plt.show()

#%% plot the g2 for 2 different intervals (and compare to normal one)

naq1 = 0 # which acquisition numbers do we work with
l1=5  #line of pixel used
l2=6  #line of pixel used

#g2 calculation slice 1
line1 = D[indices1,l1, :]
line2 = D[indices1,l2, :]
Amp1 = np.mean(line1, axis=0)
Amp2 = np.mean(line2, axis=0)
Amp12 = np.mean(line1 * line2, axis=0)
g2_1 = Amp12/Amp1/Amp2  

#g2 calculation slice 2
line1 = D[indices2,l1, :]
line2 = D[indices2,l2, :]
Amp1 = np.mean(line1, axis=0)
Amp2 = np.mean(line2, axis=0)
Amp12 = np.mean(line1 * line2, axis=0)
g2_2 = Amp12/Amp1/Amp2  

#g2 calculation normal
line1 = D[:N_aq_tu,l1, :]
line2 = D[:N_aq_tu,l2, :]
Amp1 = np.mean(line1, axis=0)
Amp2 = np.mean(line2, axis=0)
Amp12 = np.mean(line1 * line2, axis=0)
g2_0 = Amp12/Amp1/Amp2  

plt.figure()
plt.plot(g2_0,'.')
plt.plot(g2_1)
plt.plot(g2_2,'--')
plt.xlabel("pixel number")
plt.legend(["normal","slice 1","slice 2"])
plt.title(f"g2 correlations for Scan00{Nfile} - lines {l1},{l2} \n for different temporal slices ({block_size}-{step_interval}) \n for shot from {0} to {N_aq_tu}")
plt.show()



#%%IV. Class separation by position of max of intensity
#%% separation in different classes of frequencies depending one the maximum of intensity

#spectrum plot
spectrum= np.mean(D,axis=0)

plt.figure()
plt.pcolormesh(spectrum)
plt.colorbar()
plt.xlabel("pixel number")
plt.ylabel("pixel line")
plt.title(f"mean number of counts on the camera for Scan00{Nfile}")
plt.show()

#plot multiple single shot spectrum and compare them to mean one
line=4
plt.figure()
for k in range (1,100,17):
    plt.plot(D[k,line,:])
plt.plot(np.mean(D[:,line,:],axis=0),'*k')
plt.show()


#%% we take one HH for each shot, and find its maximum

line_sep = 5
p_sep_min = 680
p_sep_max = 720
N_smooth = 3 # number of steps for smoothering of the data

# SMMOTTHERING TO DO !!!!!

# average intensity over neighbouring datas
data_to_fit=D[:, line_sep, p_sep_min:p_sep_max]
Pos_max=np.argmax(data_to_fit,axis=1)+p_sep_min

# Now we separate into 2 different classes depending on intensity maximum position
classe_sep = 699.5 # separation value to separate two classes
filter1=(Pos_max< classe_sep)
filter2=np.invert(filter1)

# histogram of all maximum
plt.figure()
plt.vlines(classe_sep,0,40000,'r','--') # separation between the 2 classes
plt.hist(Pos_max,bins=100)
plt.xlabel("maximum of intensity")
plt.title(f"Scan00{Nfile}, class separation by max intensity position \n between pixels {p_sep_min} and {p_sep_max} on line{line_sep}")
plt.show()

#%%plot spectral difference

line = 5 # line to study one cam

plt.figure()
plt.plot(np.mean(D[:,line,:],axis=0),'.')
plt.plot(np.mean(D[filter1,line,:],axis=0))
plt.plot(np.mean(D[filter2,line,:],axis=0),'--')
plt.legend(["normal",f"slice 1 (<{classe_sep})",f"slice 2 (>{classe_sep})"])
plt.xlabel("pixel number")
plt.ylabel(f"spectrum intensity Scan{Nfile} line {line}")
plt.title(f"Filtering by position of maximum intensity \n between pixels {p_sep_min} and {p_sep_max} on line{line_sep}")
plt.show()


#%% plot g2 difference

l1=4  #line of pixel used for g2 calculation
l2=3  #line of pixel used for g2 calculation

line1 = D[filter1, l1, :]
line2 = D[filter1, l2, :]
Amp1 = np.mean(line1, axis=0)
Amp2 = np.mean(line2, axis=0)
Amp12 = np.mean(line1 * line2, axis=0)
g2_1 = Amp12/Amp1/Amp2  #g2 calculation

line1 = D[filter2, l1, :]
line2 = D[filter2, l2, :]
Amp1 = np.mean(line1, axis=0)
Amp2 = np.mean(line2, axis=0)
Amp12 = np.mean(line1 * line2, axis=0)
g2_2 = Amp12/Amp1/Amp2  #g2 calculation

line1 = D[:, l1, :]
line2 = D[:, l2, :]
Amp1 = np.mean(line1, axis=0)
Amp2 = np.mean(line2, axis=0)
Amp12 = np.mean(line1 * line2, axis=0)
g2_0 = Amp12/Amp1/Amp2  #g2 calculation


plt.figure()
plt.plot(g2_0,'.')
plt.plot(g2_1)
plt.plot(g2_2,'--')
plt.xlabel("pixel number")
plt.legend(["normal",f"slice 1 (<{classe_sep})",f"slice 2 (>{classe_sep})"])
plt.ylabel(f"g2 Scan{Nfile} between lines {l1}&{l2}")
plt.title(f"Filtering by position of maximum intensity \n between pixels {p_sep_min} and {p_sep_max} on line{line_sep}")
plt.show()

#%% calculation and plot for g2 2D maps

#%% "normal" map
l1=4  #line of pixel used
l2=4  #line of pixel used

line1 = D[:, l1, :]
line2 = D[:, l2, :]
Amp1 = np.mean(line1, axis=0)
Amp2 = np.mean(line2, axis=0)
Amp12_2D = np.dot(line1.T, line2) / Naq # mean of product between line and columns 
g2_2Dmap = Amp12_2D / np.outer(Amp1, Amp2) #np.outer better than simple multiplication

#if we use the same line twice, we put artificially the diagonal to 1 because it would give abberant values
if l1==l2:
    np.fill_diagonal(g2_2Dmap, 1)

#automatically center the colormap around vcenter=1
norm = colors.CenteredNorm(vcenter=1.0)

plt.figure()
plt.pcolormesh(g2_2Dmap, cmap="bwr", norm=norm)
plt.title(f"2D map of g2 of Scan00{Nfile} between lines {l2} and {l1}")
plt.xlabel("Npixel")
plt.ylabel("Npixel")
plt.colorbar()
plt.show()

#%% filterd 2D map 1


l1=4  #line of pixel used
l2=4  #line of pixel used

line1 = D[filter1, l1, :]
line2 = D[filter1, l2, :]
Amp1 = np.mean(line1, axis=0)
Amp2 = np.mean(line2, axis=0)
Amp12_2D = np.dot(line1.T, line2) / np.sum(filter1) # mean of product between line and columns 
g2_2Dmap_f1 = Amp12_2D / np.outer(Amp1, Amp2) #np.outer better than simple multiplication

#if we use the same line twice, we put artificially the diagonal to 1 because it would give abberant values
if l1==l2:
    np.fill_diagonal(g2_2Dmap_f1, 1)

#automatically center the colormap around vcenter=1
norm = colors.CenteredNorm(vcenter=1.0)

plt.figure()
plt.pcolormesh(g2_2Dmap_f1, cmap="bwr", norm=norm)
plt.title(f"2D map of g2 of Scan00{Nfile} between lines {l2} and {l1} \n filtered 1")
plt.xlabel("Npixel")
plt.ylabel("Npixel")
plt.colorbar()
plt.show()


#%% filterd 2D map 2
l1=4  #line of pixel used
l2=4  #line of pixel used

line1 = D[filter2, l1, :]
line2 = D[filter2, l2, :]
Amp1 = np.mean(line1, axis=0)
Amp2 = np.mean(line2, axis=0)
Amp12_2D = np.dot(line1.T, line2) / np.sum(filter2) # mean of product between line and columns 
g2_2Dmap_f2 = Amp12_2D / np.outer(Amp1, Amp2) #np.outer better than simple multiplication

#if we use the same line twice, we put artificially the diagonal to 1 because it would give abberant values
if l1==l2:
    np.fill_diagonal(g2_2Dmap_f2, 1)

#automatically center the colormap around vcenter=1
norm = colors.CenteredNorm(vcenter=1.0)

plt.figure()
plt.pcolormesh(g2_2Dmap_f2, cmap="bwr", norm=norm)
plt.title(f"2D map of g2 of Scan00{Nfile} between lines {l2} and {l1} \n filtered 2")
plt.xlabel("Npixel")
plt.ylabel("Npixel")
plt.colorbar()
plt.show()

#%% Substraction between 2D maps

soustract = g2_2Dmap_f2-g2_2Dmap_f1 # choose the 2 maps to substract

norm = colors.CenteredNorm(vcenter=0)
plt.figure()
plt.pcolormesh(soustract, cmap="bwr", norm=norm)
plt.title(f" substraction 2D map of g2 between filter 2 and filter 1 \n of Scan00{Nfile} between lines {l2} and {l1}")
plt.xlabel("Npixel")
plt.ylabel("Npixel")
plt.colorbar()
plt.show()
