# -*- coding: utf-8 -*-
"""
Created on Tue Jul 21 12:49:33 2026

@author: cotte

In the code we have

I. Reading of the datas
    -"read the data" => give the path to find them
    - getting the datas from the file N => save one specific file N
    - "if memory issues...." => save a portion of one specific file N
    - "read description of scans"
    - "plot camera mean signal" => check the camera image

II. "g2 calculation on the diagonal", and comparaison with the intensity signal

III. "change of the resolution"
    + g2 calculation by integrating the full signal over different pixels (lines and column)

IV. "general g2, g3 and g4 calculations on the diagonal"

V. "maps 2D of g2 between 2 lines"
    + plots of g2 over full spectrum for all lines combinations

VI.  "maps 2D of g2 between all lines of 1 pixel"

VII. conditionned g2
    -"plot histogram of one pixel"
    - calculate the conditionned g2 for multiple conditions and compare them (diag only)
    - plot conditionned g2 in 2D (only one)
    - plot conditionned between all lines of line pixel

"""

import numpy as np
import h5py
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import scipy.optimize as opt


#%% I. Read the data

file_path = r"D:\Dataset_20260619_004.h5"
f= h5py.File(file_path, "r")  # we say that f is an h5py file (open it in read mode)

#%% Getting the datas from the file N

Nfile=2 # choose one of the scans 0,2,3,4,5,6. 1 is the camera noise 

file = {}
path = f"RawData/Scan{Nfile:03d}/Detector000/DataND/CH00/Data00"
file[Nfile] = f[path][:]

# gives Naq1 ans Nacq2 the number of acquisitions, Nl the number of lines and Np the number of pixels per line
[Naq1,Nl,Np,Naq2]= file[Nfile].shape


Naq = Naq1*Naq2 #total number of acquisitions
D = np.moveaxis(file[Nfile], 3, 1).reshape(Naq, Nl, Np) # now all data are in an array of size (Naq,Nl,Np)

#%% If memory issues, register in memory only a part of a file:

Nfile=5 # choose one of the scans 0,2,3,4,5,6. 1 is the camera noise 
file = {}
path = f"RawData/Scan{Nfile:03d}/Detector000/DataND/CH00/Data00"
file[Nfile] = f[path][:]
Naq_wanted=100

# gives Naq1 ans Nacq2 the number of acquisitions, Nl the number of lines and Np the number of pixels per line
[Naq1,Nl,Np,Naq2]= file[Nfile].shape
        
D = file[Nfile][:,:,:,0:Naq_wanted]
Naq=Naq1*Naq_wanted
D=np.moveaxis(file[Nfile][:,:,:,0:100], 3, 1).reshape(Naq, Nl, Np)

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

#%% II. g2 calculation on the diagonal

l1=2  #line of pixel used
l2=3  #line of pixel used

line1 = D[:, l1, :]
line2 = D[:, l2, :]

Amp1 = np.mean(line1, axis=0)
Amp2 = np.mean(line2, axis=0)
Amp12 = np.mean(line1 * line2, axis=0)

g2 = Amp12/Amp1/Amp2  #g2 calculation

#figure plot
plt.figure()
plt.plot(g2,'k')
plt.xlabel("pixel number")
plt.ylabel("g2")
plt.title(f"g2 correlations for Scan00{Nfile} - lines {l1},{l2}")
plt.show()

# comparaison with spectral intensity:
    
plt.figure()
plt.plot(((Amp1+Amp2)-140)/np.max(Amp1+Amp2)*np.max(g2-1)*2)
plt.plot((g2-1),'k')
plt.title(f"g2-1 of Scan00{Nfile} between line {l1} and line {l2}")
plt.legend(["spectrum (a.u.)","g2-1"])
plt.show()

'''
#zoom on the figure
zoom_min =300
zoom_max =500
x = np.linspace(zoom_min,zoom_max-1,zoom_max-zoom_min)
plt.figure()
plt.plot(x,g2[zoom_min:zoom_max])
plt.xlabel("pixel number")
plt.ylabel("g2")
plt.title(f" g2 correlations for Scan00{Nfile} - lines {l1},{l2}")
plt.show()
'''
#%% III. now let's change the "spectral resolution" of the camera 
#and merge pixels from the line together to see the impact on the g2

l1=3  #line of pixel used
l2=4  #line of pixel used
res = [1,3,5,10,15] # resolution of number of pixel used
g2={}

for k in range (0,np.size(res)):
    Dreste= D.shape[2] % res[k] # troncate D
    D_truncated = D[:, :, :Np - Dreste]
    new_shape = (D_truncated.shape[0], D_truncated.shape[1], D_truncated.shape[2] // res[k], res[k])
    Df = np.sum(D_truncated.reshape(new_shape), axis=3)

    line1 = Df[:, l1, :]
    line2 = Df[:, l2, :]

    Amp1 = np.mean(line1, axis=0)
    Amp2 = np.mean(line2, axis=0)
    Amp12 = np.mean(line1 * line2, axis=0)

    g2[k] = Amp12/Amp1/Amp2  #g2 calculation


#figure plot
plt.figure()
for k in range (0,np.size(res)):
    x=np.linspace(0,res[k]*np.size(g2[k])-1,np.size(g2[k]))
    plt.plot(x, g2[k], label=f"{res[k]} pixels")
plt.xlabel("pixel number")
plt.ylabel("g2")
plt.title(f"g2 correlations for Scan00{Nfile} - lines {l1},{l2}")
plt.legend(title="Resolution")
plt.show()

#%% now let's calculate g2 by integrating over one full harmonic

spectrum= np.mean(D,axis=0)

plt.figure()
plt.plot(D[5, 3, :])
plt.xlabel("pixel number")
plt.title(f"mean signal on the camera for Scan00{Nfile}")
plt.show()

# 442 - 480 => g2 <1 en scan 002
# 520- 560 => g2 <1 en scan 002

det1=np.sum(D[:,0:3,500:560], axis=(1,2))
det2=np.sum(D[:,3:6,500:560], axis=(1,2))

g2_temp=np.mean(det1*det2)/np.mean(det1)/np.mean(det2)
print(g2_temp)


#%% IV. general g2, g3 and g4 calculation on the diagonal


l1=3  #line of pixel used
l2=4  #line of pixel used
l3=5  #line of pixel used
l4=2  #line of pixel used

line1 = D[:, l1, :]
line2 = D[:, l2, :]
line3 = D[:, l3, :]
line4 = D[:, l4, :]

Amp1 = np.mean(line1, axis=0)
Amp2 = np.mean(line2, axis=0)
Amp3 = np.mean(line3, axis=0)
Amp4 = np.mean(line4, axis=0)

Amp12 = np.mean(line1 * line2, axis=0)
Amp123 = np.mean(line1 * line2 * line3, axis=0)
Amp1234 = np.mean(line1 * line2 * line3 * line4, axis=0)
    
g2 = Amp12/Amp1/Amp2  #g2 calculation
g3=Amp123/Amp1/Amp2/Amp3  #g3 calculation
g4=Amp1234/Amp1/Amp2/Amp3/Amp4  #g4 calculation

# and coefficient of proportionality between g2 g3 and g4

def fonction(x, a, b): return a * x +b

[[a23,b23],K]=opt.curve_fit(fonction, g2, g3, p0=(1,0))
[[a24,b24],K]=opt.curve_fit(fonction, g2, g4, p0=(1,0))
[[a34,b34],K]=opt.curve_fit(fonction, g3, g4, p0=(1,0))


#%% figures plots

plt.figure()
plt.plot(g2)
plt.plot(g3)
plt.plot(g4)
plt.legend([f"g2 (lines {l1},{l2})",f"g3 (lines {l1},{l2},{l3})",f"g4 (lines {l1},{l2},{l3},{l4})"])
plt.xlabel("pixel number")
plt.title(f"correlations for Scan00{Nfile}")
plt.show()

#with only g3 and g4 depending on g2
x=np.linspace(1,np.max(g2),10)
plt.figure()
plt.plot(g2,g3,'.')
plt.plot(g2,g4,'.')
plt.plot(x,a23*x+b23)
plt.plot(x,a24*x+b24)
plt.xlabel("g2""")
plt.legend(["g3","g4",f"{a23:.3f}x {b23:.3f}",f"{a24:.3f}x {b24:.3f}"])
plt.title(f"correlations for Scan00{Nfile} - lines {l1},{l2},{l3},{l4}")
plt.show()

#with all 3 curves
x=np.linspace(1,np.max(g3+g2)/2,10)
plt.figure()
plt.plot(g2,g3,'.')
plt.plot(g2,g4,'.')
plt.plot(g3,g4,'.')
plt.plot(x,a23*x+b23)
plt.plot(x,a24*x+b24)
plt.plot(x,a34*x+b34)
plt.legend(["g3(g2)","g4(g2)","g4(g3)"])
plt.title(f"correlations for Scan00{Nfile} - lines {l1},{l2},{l3},{l4}")
plt.show()

'''
# figure plot ZOOM g2, g3, g4
zoom_min =500
zoom_max =700
x = np.linspace(zoom_min,zoom_max-1,zoom_max-zoom_min)

plt.figure()
plt.plot(x,g2[zoom_min:zoom_max])
plt.plot(x,g3[zoom_min:zoom_max])
plt.plot(x,g4[zoom_min:zoom_max])
plt.legend([f"g2 (lines {l1},{l2})",f"g3 (lines {l1},{l2},{l3})",f"g4 (lines {l1},{l2},{l3},{l4})"])
plt.xlabel("pixel number")
plt.title(f"correlations for Scan00{Nfile}")
plt.show()
'''

#%% V. maps 2D of g2 between 2 lines

l1=4  #line of pixel used
l2=5  #line of pixel used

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


#%% VI. maps 2D of g2 between all lines of 1 pixel

pixel=690  #line of pixel used

lines = D[:, :, pixel]  
Amps = np.mean(lines, axis=0)
Amp_2D_matrix = np.dot(lines.T, lines) / Naq
Amp_outer = np.outer(Amps, Amps)
g2_2Dmap_all = Amp_2D_matrix / Amp_outer
np.fill_diagonal(g2_2Dmap_all, 1)

#automatically center the colormap around vcenter=1
norm = colors.CenteredNorm(vcenter=1.0)

plt.figure()
plt.pcolormesh(g2_2Dmap_all, cmap="bwr", norm=norm)
plt.title(f"2D map of g2 of Scan00{Nfile} of pixel {pixel}")
plt.xlabel("Nline")
plt.ylabel("Nline")
plt.colorbar()
plt.show()


#%% plot all g2 for all the lines cominations on top of each other

plt.figure()

for k in range(0,Nl):
    for j in range(k,Nl):
        line1 = D[:, k, :]
        Amp1 = np.mean(line1, axis=0)
        if j!=k:  
          line2 = D[:, j, :]  
          Amp2 = np.mean(line2, axis=0)
          Amp12 = np.mean(line1 * line2, axis=0)
          g2 = Amp12/Amp1/Amp2  #g2 calculation
          plt.plot(g2,label=f"{j}&{k}")
          
plt.xlabel("pixel number")
plt.ylabel("g2")
plt.legend(title="lines used")
plt.title(f"g2 correlations in between all lines for Scan00{Nfile}")
plt.show()

#%% VII. Conditioning of g2 measurements

#%%histogramm of values of pixel xxx:
    
line_pixel_cond=3
pixel_cond=387

plt.figure()
plt.hist(D[:, line_pixel_cond, pixel_cond].reshape(-1),bins=400)
plt.xlabel("intensity")
plt.title(f"histogram of Scan00{Nfile}, value of pixel {pixel_cond} - line {line_pixel_cond}") 
plt.xlabel("number of electron counts")
plt.show()


#%% We calculate the g2 conditionned on the diagonal only

line_pixel_cond=3
pixel_cond=387

l1=3  #line of pixel used for g2 calc
l2=4  #line of pixel used for g2 calc

thresholds_up=[130] # list of uper threshold bound for conditioning
thresholds_low=[00] # list of lower threshold bound for conditioning
Ncond=len(thresholds_low)
condition_array = D[:, line_pixel_cond, pixel_cond]
sizemask=np.zeros(Ncond)

line1 = D[:, l1, :]
line2 = D[:, l2, :]
Amp1 = np.mean(line1, axis=0)
Amp2 = np.mean(line2, axis=0)
Amp12 = np.mean(line1 * line2, axis=0)
g2 = Amp12/Amp1/Amp2  #g2 calculation
xaxis=np.zeros(len(line1))

plt.figure()
plt.plot(g2,'k',label="normal g2")
for k in range(0,Ncond):
    mask= ((condition_array< thresholds_up[k]) & (condition_array > thresholds_low[k]))
    sizemask[k] = mask.sum()
    print(f"size of mask {k}: {sizemask[k]}")
    line1 = D[mask, l1, :]
    line2 = D[mask, l2, :]
    Amp1 = np.mean(line1, axis=0)
    Amp2 = np.mean(line2, axis=0)
    Amp12 = np.mean(line1 * line2, axis=0)
    g2_cond = Amp12/Amp1/Amp2  #g2 calculation
    plt.plot(g2_cond,'-*',label=f"line {line_pixel_cond} \n {thresholds_low[k]}< pixel<{thresholds_up[k]} a.u.")
plt.title(f"for conditioning on pixel {pixel_cond}, line {line_pixel_cond}")
plt.xlabel("pixel number")
plt.ylabel(f"g2 scan 00{Nfile} lines {l1}&{l2}")
plt.legend()
plt.figtext(0.74, 0.65, f"Number data used: \n    {sizemask}")
plt.show()  


#%% plot conditionned g2 in 2D (only one condition)

line_pixel_cond=3
pixel_cond=405

l1=3  #line of pixel used for g2 calc
l2=3  #line of pixel used for g2 calc

thresholds_up= 70 # only one number
thresholds_low=0 # only one number
condition_array = D[:, line_pixel_cond, pixel_cond]
mask= ((condition_array< thresholds_up) & (condition_array > thresholds_low))
sizemask= mask.sum()
print(sizemask)

line1 = D[mask, l1, :]
line2 = D[mask, l2, :]
Amp1 = np.mean(line1, axis=0)
Amp2 = np.mean(line2, axis=0)
Amp12_2D = np.dot(line1.T, line2) / sizemask # mean of product between line and columns
g2_2Dmap = Amp12_2D / np.outer(Amp1, Amp2) #np.outer better than simple multiplication

#if we use the same line twice, we put artificially the diagonal to 1 because it would give abberant values
if l1==l2:
    np.fill_diagonal(g2_2Dmap, 1)

#automatically center the colormap around vcenter=1
norm = colors.CenteredNorm(vcenter=1.0)

plt.figure()
plt.pcolormesh(g2_2Dmap, cmap="bwr", norm=norm)
plt.title(f"2D map of g2 of Scan00{Nfile} between lines {l2} & {l1}\n conditionned by pixel {pixel_cond} of line {line_pixel_cond} \n {thresholds_low}< pixel<{thresholds_up} a.u. ")
plt.xlabel("Npixel")
plt.ylabel("Npixel")
plt.figtext(0.2, 0.7, f"Number data used: \n{sizemask}")
plt.colorbar()
plt.show()



#%% conditionned g2 between all lines for one pixel (only one condition)

line_pixel_cond=3
pixel_cond=405
pixel= 405

thresholds_up= 76 # only one number
thresholds_low=0 # only one number
condition_array = D[:, line_pixel_cond, pixel_cond]
mask= ((condition_array< thresholds_up) & (condition_array > thresholds_low))
sizemask= mask.sum()
print(sizemask)

lines = D[mask, :, pixel]  
Amps = np.mean(lines, axis=0)
Amp_2D_matrix = np.dot(lines.T, lines) / sizemask
Amp_outer = np.outer(Amps, Amps)
g2_2Dmap_all = Amp_2D_matrix / Amp_outer
np.fill_diagonal(g2_2Dmap_all, 1)

#automatically center the colormap around vcenter=1
norm = colors.CenteredNorm(vcenter=1.0)

plt.figure()
plt.pcolormesh(g2_2Dmap_all, cmap="bwr", norm=norm)
plt.title(f"2D map of g2 of Scan00{Nfile} of pixel {pixel}\n conditionned by pixel {pixel_cond} of line {line_pixel_cond} \n {thresholds_low}< pixel<{thresholds_up} a.u. ")
plt.xlabel("Nline")
plt.ylabel("Nline")
plt.figtext(0.2, 0.7, f"Number data used: \n    {sizemask}")
plt.colorbar()
plt.show()

 