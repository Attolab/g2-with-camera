# -*- coding: utf-8 -*-
"""
Created on Tue Jun 30 14:50:47 2026

@author: Viviane

NOISE ANALYSIS 
"""


import numpy as np
import h5py
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import json


#%% getting the noise file

file_path = r"C:\Users\Viviane\Desktop\python_fast_cam\datas\Dataset_20260619_004.h5"
f= h5py.File(file_path, "r")  # we say that f is an h5py file (open it in read mode)

def print_structure(name,obj):
    print(name, type(obj))
    
f.visititems(print_structure) # for each item in f, we get the name and the structure type

fnoise= f["RawData/Scan001/Detector000/DataND/CH00/Data00"][:]



#size : (11,10,2048,1000)

#%% plot one acquisition of the noise

plt.pcolormesh(fnoise[10,:,:,1])
plt.colorbar()
plt.title("example of on shot (10-1) of noise acquisition \n Dataset_20260619_004.h5")
plt.xlabel("pixel number")
plt.ylabel("pixel number")
plt.show()

#%% calculation of mean and variance of the noise

list_mean_noise = np.zeros([10,2048])
list_var_noise = np.zeros([10,2048])

for l in range(0,10):
    for c in range(0,2048):
        temp = fnoise[:,l,c,:].reshape(-1)
        list_mean_noise[l,c] = np.mean(temp)
        list_var_noise[l,c] = np.var(temp)
        
        
#%% analysis of mean value of each pixel of the camera

plt.figure()
plt.pcolormesh(list_mean_noise)
plt.title(f" global mean value of camera noise: {np.mean(list_mean_noise):.1f} ")
plt.xlabel("pixel number")
plt.ylabel("pixel number")
plt.colorbar()
plt.show()

plt.hist(list_mean_noise.reshape(-1),bins=1000)
plt.title("histogram of pixel mean noise")
plt.axvline(np.mean(list_mean_noise),color="r",linestyle=':')
plt.figtext(0.2, 0.65, f"mean: {np.mean(list_mean_noise):.3f}")
plt.figtext(0.2, 0.6, f"variance: {np.var(list_mean_noise):.3f}")
plt.xlabel("mean value of pixel noise")
plt.ylabel("occurence")
plt.show()

     
#%% analysis of variance of each pixel


plt.pcolormesh(list_var_noise)
plt.title(f" global variance value of camera noise: {np.mean(list_var_noise):.1f} ")
plt.xlabel("pixel number")
plt.ylabel("pixel number")
plt.colorbar()
plt.show()  

plt.hist(list_var_noise.reshape(-1),bins=1000)
plt.title("histogram of pixel variance noise")
plt.axvline(np.mean(list_var_noise),color="r",linestyle=':')
plt.figtext(0.2, 0.65, f"mean: {np.mean(list_var_noise):.3f}")
plt.figtext(0.2, 0.6, f"variance: {np.var(list_var_noise):.3f}")
plt.xlabel("variance value of pixel noise")
plt.ylabel("occurence")
plt.show()

plt.hist(list_var_noise.reshape(-1),bins=1000,range =[0,30])
plt.title("histogram of pixel variance noise - zoom")
plt.axvline(np.mean(list_var_noise),color="r",linestyle=':')
plt.figtext(0.6, 0.65, f"mean: {np.mean(list_var_noise):.3f}")
plt.figtext(0.6, 0.6, f"variance: {np.var(list_var_noise):.3f}")
plt.xlabel("variance value of pixel noise")
plt.ylabel("occurence")
plt.show()


#%% study of high values of pixels (very high)
abberant_var1=np.where(list_var_noise > 10, 1, 0) # (cond, value if true, then value if false)
plt.pcolormesh(abberant_var1)
plt.title("values of variance \n yellow correspond to variance above 10")
plt.xlabel("pixel number")
plt.ylabel("pixel number")
plt.show()


#%% plot for one pixel of the camera at a time

#test one 1 pixel (l,c) that needs to be in the range (10,2048)
# the one with the most noise : (8,1177)
# the one with the less noise : (7,1628)

l=7
c= 1628

hist_noise = fnoise[:,l,c,:].reshape(-1)

plt.hist(hist_noise,bins=200)
plt.xlabel("noise level")
plt.title(f"noise histogram of pixel {l}x{c} \n (constant noise of 70 added numerically by the camera)")
plt.figtext(0.7, 0.7, f"mean: {np.mean(hist_noise):.3f}")
plt.figtext(0.7, 0.65, f"var: {np.var(hist_noise):.3f}")
plt.figtext(0.7,0.6,"best pixel")
plt.show()


#%% g2 calculation of noise by taking 2 different lines :
    
l1=5  #line of pixel used
l2=6  #line of pixel used

Amp1 = np.zeros(2048)
Amp2 = np.zeros(2048)
Amp12 = np.zeros(2048)
Amp11 = np.zeros(2048)
Amp22 = np.zeros(2048)

for k in range(0,2048):
    Amp1[k] = np.mean(fnoise[:,l1,k,:].reshape(-1))
    Amp2[k] = np.mean(fnoise[:,l2,k,:].reshape(-1))
    Amp12[k]= np.mean(fnoise[:,l1,k,:].reshape(-1)*fnoise[:,l2,k,:].reshape(-1))
    Amp11[k]=np.mean(fnoise[:,l1,k,:].reshape(-1)**2)
    Amp22[k]=np.mean(fnoise[:,l2,k,:].reshape(-1)**2)

g2_0 = Amp12/Amp1/Amp2  #g2 calculation

 

plt.figure(2)
plt.plot(((Amp1+Amp2)/2-70)/50000+0.0001)
plt.plot((g2_0-1),'k')
plt.title(f"g2 evolution of noise between line {l1} and line {l2}")
plt.legend(["mean noise intensity (renormalized)","g2-1"])
plt.xlabel("pixel number")
plt.show()

#%% g2 calculation of noise by taking the same line  :

plt.figure(3)
plt.semilogy((Amp11/Amp1**2-1))
plt.semilogy((Amp22/Amp2**2-1))
plt.semilogy((g2_0-1),'k')
plt.title("Effect of calculating g2 by using twice the same pixel line")
plt.ylabel("g2-1")
plt.xlabel("pixel number")
plt.legend([f"line {l1} with line {l1}",f"line {l2} with line {l2}",f"line {l1} with line {l2}"])


#%% 2D version of noise correlation : all pixels from one line with all pixel of other line

l1=2
l2=7

g2_2Dmap = np.zeros([2048,2048])
for j in range(0,2048):
    amp1 = fnoise[:,l1,j,:].reshape(-1)
    Amp1 = np.mean(amp1)
    for k in range(j,2048):
        amp2 = fnoise[:,l2,k,:].reshape(-1)
        Amp2= np.mean(amp2)
        Amp12= np.mean(amp2*amp1)
        g2_2Dmap[j,k]=Amp12/Amp1/Amp2
        g2_2Dmap[k,j]=g2_2Dmap[j,k]
    print(j) 

#%% plot figure 2D g2

norm = colors.CenteredNorm(vcenter=0)

plt.pcolormesh(g2_2Dmap-1, cmap="bwr", norm=norm)
plt.title(f"2D map of g2-1 of noise between lines {l2} and {l1}")
plt.xlabel("Npixel")
plt.ylabel("Npixel")
plt.colorbar()
plt.show()

#%%plot figure 2D g2 zoom

norm = colors.CenteredNorm(vcenter=0)

xmin=1200
xmax=1400
ymin=1200
ymax=1400

x = np.linspace(xmin, xmax, xmax-xmin+1)
y = np.linspace(ymin, ymax, ymax-ymin+1)
X, Y = np.meshgrid(x, y)

plt.pcolormesh(X,Y,g2_2Dmap[xmin:xmax,ymin:ymax]-1, cmap="bwr", norm=norm)
plt.title(f"2D map of g2-1 of noise between lines {l2} and {l1} - zoom")
plt.xlabel("Npixel")
plt.ylabel("Npixel")
plt.colorbar()
plt.show()

#%% histogramm g2 noise
plt.hist(g2_2Dmap.reshape(-1)-1,bins=500)
plt.xlabel("g2-1")
plt.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
plt.ylabel("occurence")
plt.title(f"histogram of g2 values within a 2D map between lines {l2} and {l1} ")
plt.figtext(0.15, 0.65, f"mean g2: {np.mean(g2_2Dmap.reshape(-1)-1):.3e} +1")
plt.figtext(0.15, 0.6, f"g2 variance: {np.var(g2_2Dmap.reshape(-1)-1):.3e}")
plt.show()


#%%zoom

plt.hist(g2_2Dmap.reshape(-1)-1,bins=100,range =[-1e-4,1e-4] )
plt.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
plt.xlabel("g2-1")
plt.ylabel("occurence")
plt.title(f"histogram of g2 values within a 2D map between lines {l2} and {l1} ")
plt.show()




#%% error correction on 1 pixel at a time


#%% getting signal data
fsig= f["RawData/Scan000/Detector000/DataND/CH00/Data00"][:] # import signal

#%% plot one acquisition of the signal
plt.pcolormesh(fsig[10,:,500:600,1])
plt.colorbar()
plt.title("example of on shot (10-1) of noise acquisition \n Dataset_20260619_004.h5")
plt.xlabel("pixel number")
plt.ylabel("pixel number")
plt.show()


#%% comparing histogram with noise and with signal
l=4
c= 518

hist_noise = fnoise[:,l,c,:].reshape(-1)
hist_sig = fsig[:,l,c,:].reshape(-1)

plt.hist(hist_sig,bins=2000)
plt.xlabel("signal level")
plt.title(f"signal of pixel {l}x{c}")
plt.figtext(0.7, 0.7, f"mean: {np.mean(hist_sig):.3f}")
plt.figtext(0.7, 0.65, f"var: {np.var(hist_sig):.3f}")
plt.show()

plt.hist(hist_noise,bins=200)
plt.xlabel("signal level")
plt.title(f"noise histogram of pixel {l}x{c} \n (constant noise of 70 added numerically by the camera)")
plt.figtext(0.7, 0.7, f"mean: {np.mean(hist_noise):.3f}")
plt.figtext(0.7, 0.65, f"var: {np.var(hist_noise):.3f}")
plt.show()







#%% BROUILLON UNSUSED


#%% verify fft of noise
import scipy

k=scipy.fft.fft2(g2_2Dmap_2s2)
 #%%
plt.figure(2)
#plt.plot(((Amp1+Amp2)/2-70)/10000)
plt.imshow(np.abs(k),'.k')
plt.show()

#%% make datas clean and reshapes to use them easily ??? => too long

shaped_noise = np.zeros([10,2048,11000])
shaped_cross_mean = np.zeros([10,10,2048,2048])
shaped_means = np.zeros([10,2048])

for k in range(0,10):
    print(k)
    for j in range (0,2048):
        shaped_noise[k,j,:]=fnoise[:,k,j,:].reshape(-1)
        for l in range(k,10):
            for c in range(0,2048):
                shaped_cross_mean[k,l,j]=np.mean(shaped_noise[k,j,:]*shaped_noise[l,c,:])   
            shaped_cross_mean[l,k,j,:]=shaped_cross_mean[k,l,j,:]
    shaped_means[k,:]=np.mean(shaped_noise[l,:,:],axis=1)
        
