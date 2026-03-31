import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.optimize as so
import importpw
import writepw
import importflowcyte
import compensateflowcyte as cfc
import imgprofiler as profiler
import glob
import sys

accname='FL10-A'
fretname='FL04-A'
volname='FL29-A'

def getNiceColorMap():
    '''
    get a nice colormap for plotting (wrapper from importpw)
    '''
    return importpw.getNiceColormap(True)

def getFCSDf(path):
    '''
    wrapper for compensateflowcyte.getFCSFile that returns a dataframe
    '''
    return cfc.getFileAsDF2(path)

def getAvgFRET(hist,ybins,ctthresh=10):
    '''
    get the average fret values for each vertical histogram bin
    '''
    bincentersy=[0.5*(ybins[i-1]+ybins[i]) for i in range(1,len(ybins))]
    ctsum=np.sum(hist,axis=1)
    avgfret=[np.sum(bincentersy*hist[i,:])/ctsum[i]  if ctsum[i]>ctthresh else float('nan') for i in range(hist.shape[0])]
    return np.array(avgfret)

def getHistSpline(fname,minconc,maxconc,minamfret,maxamfret,volRep=False,showplots=False):
    '''
    get the histogram and spline values
    '''
    df,metadict=getFCSDf(fname)
    df['acceptor']=df[accname]/1e+6
    if(volRep):
        df['acceptor']=df[accname]/df[volname]
    df['amfret']=df[fretname]/df[accname]
    histbins=importpw.get2DHistBins(4,minconc,maxconc,minamfret,maxamfret,True,False)
    cx=[0.5*(histbins[0][i-1]+histbins[0][i]) for i in range(1,len(histbins[0]))]
    pix,_,_=np.histogram2d(df['acceptor'],df['amfret'],histbins)
    #spline,stdev,count=du.getHistProfile(pix,histbins[1][:-1])
    spline=getAvgFRET(pix,histbins[1])
    if(showplots):
        fig,ax=plt.subplots()
        ax.pcolormesh(histbins[0],histbins[1],pix.T,cmap=getNiceColorMap())
        plt.plot(cx,spline,'k-',lw=3)
        ax.set_xscale('log')
        plt.xlabel('Acceptor')
        plt.ylabel('AmFRET')
        plt.show()
    return histbins,spline,pix

"""
def getHistProfile(hist,axis,minct=1.0):
    '''
    get the mean and stdev and count profile of a histogram along the x axis
    input is the histogram and the axis values
    output is the mean, stdev, and count profiles
    '''
    #multiply the axis by the histogram
    mult=axis*hist
    mult2=axis*axis*hist
    count=hist.sum(axis=1)
    #get the mean and stdev
    with np.errstate(divide='ignore', invalid='ignore'):
        mean=mult.sum(axis=1)/count
    mean[count<minct]=np.nan
    with np.errstate(divide='ignore', invalid='ignore'):
        stdev=np.sqrt(mult2.sum(axis=1)/count-mean*mean)
        stdev*=np.sqrt(count/(count-1.0))
    stdev[count<minct]=np.nan
    return mean,stdev,count
"""

def getHistPercentile(hist,axis,percentile):
    '''
    get the value of the axis at the given percentile of the histogram
    input is a histogram and the axis values and the percentile (0-100)
    output is the value of the axis at the given percentile
    '''
    #get the cumulative histogram
    if(axis is None): axis=range(len(hist))
    sumval=hist.sum()
    if(sumval==0.0):
        return axis[0]
    #cum=np.array([(hist[i]/sumval+cum[i-1]) if(i>0) else (hist[i]/sumval) for i in range(len(hist))])
    cum=np.cumsum(hist)/sumval
    frac=percentile/100.0
    nextpos=np.argmax(cum>=frac)
    if(nextpos==0):
        if(cum[1]<frac):
            return axis[-1]
    if(cum[nextpos]==frac):
        return axis[nextpos]
    else:
        rem=cum[nextpos]-frac
        return axis[nextpos-1]+rem*(axis[nextpos]-axis[nextpos-1])

def getGate(directory,name,outdir,roiname,minconc,maxconc,minamfret,maxamfret,
           startcrop,uppercentile,gateper,gateshift,showplots=False,volRep=False):
    '''
    get the gate profile from a negative control fcs file
    input is the directory and name of the fcs file, the output directory and name of the gate file,
    the minimum and maximum concentrations and amfret values, the start crop value, the upper percentile
    for the gate, the gate percentile, and the gate shift in bins
    showplots is a boolean to show the plots and volRep is a boolean to normalize the acceptor by the volume
    the gate is saveed as a .csv file with the x and y coordinates of the gate
    output is the x and y coordinates of the gate and the histogram
    '''
    #if(name.endswith('.roi')):
    if(name.endswith('.gate.csv')):
        #already an roi, just copy to the output
        #output to .gate.csv instead of an roi file (unnecessary complexity)
        #decoder=importroi.RoiDecoder()
        #roi=decoder.readroi(directory+name)
        #encoder=exportroi.RoiEncoder()
        #encoder.writeRoi(roi,outdir+roiname)
        pd.read_csv(directory+name).to_csv(outdir+roiname)
        return
    #load the fcs data
    chnames,columns,meta=importflowcyte.getFCSFile(directory+name)
    #now calculate the acceptor and amfret data sets
    #find the desired column names
    if(columns is None or columns.shape[1]<1):
        print("No data in the fcs file",file=sys.stderr)
        return
    ncells=columns.shape[1]
    acccol=chnames.index(accname)
    fretcol=chnames.index(fretname)
    acceptor=columns[acccol]/1000000.0
    amfret=columns[fretcol]/columns[acccol]
    if(volRep):
        if(volname in chnames):
            volcol=chnames.index(volname)
            acceptor=columns[acccol]/columns[volcol]
        else:
            print("Volume reporter column not found in the fcs file", file=sys.stderr)
            return None

    xcoords,ycoords,hists=getGate2(amfret,acceptor,minconc,maxconc,minamfret,maxamfret,
        startcrop,uppercentile,gateper,gateshift,showplots)
    pd.DataFrame({'x':xcoords,'y':ycoords}).to_csv(outdir+roiname)
    return xcoords,ycoords,hists

def getGate2(amfret,acceptor,minconc,maxconc,minamfret,maxamfret,
           startcrop,uppercentile,gateper,gateshift,showplots=False):
    '''
    #same as getGate but takes the acceptor and amfret already calculated and doesn't save the gate file
    '''
    #now get the amfret histogram
    histbins=importpw.get2DHistBins(4,minconc,maxconc,minamfret,maxamfret,True,False)
    pix,_,_=np.histogram2d(acceptor,amfret,histbins)
    if(showplots):
        fig,ax=plt.subplots()
        ax.pcolormesh(histbins[0],histbins[1],pix.T,cmap=importpw.getNiceColormap(True))
        ax.set_xscale('log')
        plt.xlabel('Acceptor')
        plt.ylabel('AmFRET')
        plt.show()

    #get the upper limit for our gate
    uplim=np.percentile(acceptor,uppercentile)
    print('gating upper limit = '+str(uplim), file=sys.stderr)
    lowlim=startcrop
    #return pix

    #generate the x axis
    logxmin=np.log(minconc)
    logxmax=np.log(maxconc)
    #logxinc=(logxmax-logxmin)/(255.0)
    width=256
    height=256
    xvals=np.exp(np.linspace(logxmin,logxmax,width,endpoint=False))
    #bin by 4
    xvalsbinned=np.mean(np.reshape(xvals,(int(width/4),4)),axis=1)
    #generate the yaxis
    #yvals=np.linspace(minamfret,maxamfret,height,endpoint=False)
    yvals=np.linspace(0,height,height,endpoint=False)
    yvalsbinned=np.mean(np.reshape(yvals,(int(height/4),4)),axis=1)
    firstbin=np.argmax(xvalsbinned>=lowlim)
    lastbin=np.argmax(xvalsbinned>=uplim)-1
    print('gate bin limits: '+str(firstbin)+","+str(lastbin), file=sys.stderr)
    #bin the histogram (it's already binned but need to pad it at the upper end)
    #hists=[]
    #for i in range(int(width/4)):
    #    temp=[np.mean(np.reshape(pix[:,i*4+j],(int(width/4),4)),axis=1) for j in range(4)]
    #    hists.append(np.mean(np.array(temp),axis=1))
    hists=[np.append(pix[i,:],0) for i in range(pix.shape[0])]
    hists.append(np.zeros(pix.shape[1]+1,dtype=int))
    #hists=np.array(hists)
    gatevals=[getHistPercentile(hists[i],yvalsbinned,gateper) for i in range(firstbin,lastbin+1)]
    lowval=gatevals[0]
    upval=gatevals[-1]
    gatevals=np.array([lowval]*firstbin+gatevals+[upval]*(len(hists)-lastbin-1))
    print('gate limit values: '+str(lowval)+','+str(upval), file=sys.stderr)
    #smooth the gates with a 5 window boxcar
    smoothed=[gatevals[(i-2):(i+3)].mean() for i in range(2,len(gatevals)-2)]
    gatevals=np.array(list(gatevals[0:2])+smoothed+list(gatevals[-2:]))
    if(showplots):
        plt.plot(xvalsbinned,gatevals)
        plt.xscale('log')
        plt.show()

    #finally map the gate values back to bin coordinates and save the gate roi
    xcoords=[width-1,width-1,0,0]+[i*4+2 for i in range(int(width/4))]
    ycoords=[0,height-1,height-1,0]+[(height-7-int(gatevals[i])-gateshift) for i in range(len(gatevals))]
    ycoords[0]=ycoords[-1]
    ycoords[3]=ycoords[4]
    #roi=importroi.Roi(xcoords,ycoords,rtype=0)
    #encoder=exportroi.RoiEncoder()
    #encoder.writeRoi(roi,outdir+roiname)
    return xcoords,ycoords,hists


def getGateIndices(poly,xvals,yvals):
    '''
    returns the indices of the points in the polygon
    input is the polygon coordinates and the x and y values of the points
    '''
    ingate=[profiler.polyContains(poly,np.array([yvals[i],xvals[i]])) for i in range(len(xvals))]
    return np.where(ingate)[0]

def getRectIndices(rect,xvals,yvals):
    '''
    returns the indices of the points in the rectangle
    input is the rectangle coordinates and the x and y values of the points
    '''
    ingate=(xvals>=rect[0]) & (xvals<(rect[2]-rect[0])) & (yvals>=rect[1]) & (yvals<(rect[1]+rect[3]))
    return np.where(ingate)[0]

def getStats(acceptor,amfret,plotindices,gateindices,orig_acc=None):
    '''
    returns the stats for the acceptor and amfret values
    input is the acceptor and amfret values, the indices of the points to plot,
    the indices of the points in the gate, and the original acceptor values (optional)
    output is a list of stats
    #stats are 0accavg,1accstdev,2loweraccavg,3loweraccstdev,4upperaccavg,
    #5upperaccstdev,6upperamfretavg,7upperamfretstdev,8orig_accavg
    '''
    stats=[0.0]*9
    if(plotindices is None or len(plotindices)<1):
        return stats
    if(gateindices is None or len(gateindices)<1):
        return stats
    plotacc=acceptor[plotindices]
    plotamfret=amfret[plotindices]
    gateacc=acceptor[gateindices]
    gateamfret=amfret[gateindices]
    ngate=len(gateindices)
    nplot=len(plotindices)
    nnotgate=nplot-ngate
    stats[0]=plotacc.mean()
    stats[1]=plotacc.std()
    stats[2]=gateacc.mean()
    stats[3]=gateacc.std()
    #orig_acc is the acceptor without volume normalization
    if(orig_acc is not None):
        stats[8]=orig_acc[plotindices].mean()
    else:
        stats[8]=stats[0]
    notgatesum=stats[0]*nplot-stats[2]*ngate
    if(nnotgate>0):
        stats[4]=notgatesum/nnotgate
    gatesumsq=(stats[3]*stats[3]+stats[2]*stats[2])*ngate
    totsumsq=(stats[1]*stats[1]+stats[0]*stats[0])*nplot
    notgatesumsq=totsumsq-gatesumsq
    if(nnotgate>0):
        stats[5]=np.sqrt(notgatesumsq/nnotgate-stats[4]*stats[4])
    gateamfretavg=gateamfret.mean()
    amfretavg=plotamfret.mean()
    if(nnotgate>0):
        stats[6]=(amfretavg*nplot-gateamfretavg*ngate)/nnotgate
    gateamfretstdev=gateamfret.std()
    amfretstdev=plotamfret.std()
    gateamfretsumsq=(gateamfretstdev*gateamfretstdev+gateamfretavg*gateamfretavg)*ngate
    totamfretsumsq=(amfretstdev*amfretstdev+amfretavg*amfretavg)*nplot
    notgateamfretsumsq=totamfretsumsq-gateamfretsumsq
    if(nnotgate>0):
        stats[7]=np.sqrt(notgateamfretsumsq/nnotgate-stats[6]*stats[6])
    return stats

def stretchedExp(xvals,*params):
    '''
    returns a stretched exponential function
    #typically parameters include baseline and amp but here those are always fixed
    #this version fixes xshift to 0
    '''
    temp=xvals/params[0]
    #base=np.array([params[0]]*len(xvals))
    func=1.0*(1.0-np.exp(-0.693*(temp**params[1])))
    return func

def stretchedExp2(xvals,*params):
    '''
    returns a stretched exponential function
    #typically parameters include baseline and amp but here those are always fixed
    #this version doesn't fix xshift
    '''
    temp=(xvals-params[2])/(params[0]-params[2])
    #base=np.array([params[0]]*len(xvals))
    func=1.0*(1.0-np.exp(-0.693*(temp**params[1])))
    func[xvals<params[2]]=0.0
    return func

def fitStretchedExp(xvals,yvals,minec50,maxec50,fixxshift=True,geterrs=True):
    '''
    fits a stretched exponential function to the data
    input is the x and y values, the minimum and maximum ec50 values to use,
    whether to fix xshift to 0, and whether to return the errors
    output is the fit parameters, the fit function, the chi squared, and the fit errors
    #parameters are baseline,amp, ec50, alpha, and xshift
    #baseline and amp are fixed to 0 and 1
    #xshift is optionally fixed to 0
    '''
    global fix
    fix=fixxshift
    guesses=initEC50(xvals,yvals,minec50,maxec50)
    if(fixxshift):
        sparams=np.array([guesses[0],guesses[1]])
        constraints=np.array([[minec50,maxec50],
                    [0.1,10.0]])
        try:
            fitparams,_=so.curve_fit(stretchedExp,xvals,yvals,sparams,bounds=(constraints[:,0],constraints[:,1]),method='trf')
        except Exception as e:
            return np.zeros(2,dtype=float),np.zeros(len(xvals),dtype=float),0.0,np.zeros(2,dtype=float)
        if(geterrs):
            errs=getStretchedMCErrs(stretchedExp,xvals,yvals,fitparams,bounds=(constraints[:,0],constraints[:,1]),ntrials=100)
        else:
            errs=np.zeros(2,dtype=float)
        fit=stretchedExp(xvals,*fitparams)
        c2=np.sum((yvals-fit)**2)/(len(yvals)-2)
        return fitparams,fit,c2,errs
    else:
        sparams=np.array([guesses[0],guesses[1],0.0])
        constraints=np.array([[minec50,maxec50],
                    [0.1,10.0],
                    [0.0,maxec50]])
        try:
            fitparams,_=so.curve_fit(stretchedExp2,xvals,yvals,sparams,bounds=(constraints[:,0],constraints[:,1]),method='trf')
        except Exception as e:
            return np.zeros(3,dtype=float),np.zeros(len(xvals),dtype=float),0.0,np.zeros(3,dtype=float)
        if(geterrs):
            errs=getStretchedMCErrs(stretchedExp2,xvals,yvals,fitparams,bounds=(constraints[:,0],constraints[:,1]),ntrials=100)
        else:
            errs=np.zeros(3,dtype=float)
        fit=stretchedExp2(xvals,*fitparams)
        c2=np.sum((yvals-fit)**2)/(len(yvals)-3)
        return fitparams,fit,c2,errs

def getStretchedMCErrs(sfunc,xvals,yvals,params,bounds,ntrials,outsimparams=False):
    '''
    gets the errors for the fit parameters by running a monte carlo simulation
    input is the fit function, the x and y values, the fit parameters, the bounds for the parameters,
    the number of trials to run, and whether to return the simulated parameters
    output is the standard deviation of the fit parameters and optionally the simulated parameters
    '''
    fit=sfunc(xvals,*params)
    stdev=np.std(yvals-fit)
    try:
        simparams=[so.curve_fit(sfunc,xvals,fit+np.random.normal(scale=stdev,size=len(yvals)),params,bounds=bounds,method='trf')[0] for i in range(ntrials)]
    except Exception as e:
        simparams=np.zeros((ntrials,len(params)),dtype=float)
    simparams=np.array(simparams)
    if(outsimparams):
        return simparams.std(axis=0),simparams
    else:
        return simparams.std(axis=0)

def initEC50(xvals,yvals,minec50,maxec50):
    ec50=minec50
    ec50vals=[]
    while ec50<=maxec50:
        ec50vals.append(ec50)
        ec50=ec50*1.01
    #if we accidentally constrained too much just use the minimum value
    if(len(ec50vals)<1):
        ec50vals=[minec50]
    alphavals=[2.0,4.0,6.0]
    c2vals=[[np.sum((stretchedExp(xvals,*[ec50,alpha])-yvals)**2) for ec50 in ec50vals] for alpha in alphavals]
    c2vals=np.array(c2vals)
    minindex=np.argmin(c2vals.flatten())
    minindex0=int(np.mod(minindex,len(ec50vals)))
    minindex1=int(minindex/len(ec50vals))
    return [ec50vals[minindex0],alphavals[minindex1],c2vals[minindex1,minindex0],1.0,0.0]

def gausFunc(xvals,*params):
    '''
    gaussian function
    input is the x values and the parameters
    output is the y values
    #params are base,amp,xc,stdev
    '''
    return params[0]+params[1]*np.exp(-(xvals-params[2])**2/(2.0*params[3]**2))

def guessGausParams(xvals,yvals):
    xc=np.argmax(yvals)
    maxval=max(yvals)
    minval=min(yvals)
    square=yvals>0.5*(maxval+minval)
    last=np.argmax(~square[xc:])+xc
    first=xc-np.argmax(~np.flip(square[:(xc+1)]))
    fwhm=xvals[last]-xvals[first]
    return [minval,maxval,xvals[xc],fwhm/2.35]

def fitGaus(xvals,yvals):
    '''
    fits a gaussian to the data
    input is the x and y values
    output is the fit parameters
    '''
    params=guessGausParams(xvals,yvals)
    constraints=[[params[0]-0.5*params[1],params[0]+0.5*params[1]],
                [0.0,10.0*params[1]],
                [xvals[0],xvals[-1]],
                [0.2*(xvals[1]-xvals[0]),(xvals[-1]-xvals[0])]]
    constraints=np.array(constraints)
    try:
        fitparams,_=so.curve_fit(gausFunc,xvals,yvals,params,bounds=(constraints[:,0],constraints[:,1]),method='trf')
    except Exception as e:
        fitparams=np.zeros(4,dtype=float)
    return fitparams

def detect2DHistBiphasic(acceptor,amfret,startx,endx,starty,endy,peakwindow,showfit=True):
    '''
    detects a biphasic distribution in a 2D histogram
    input is the acceptor and amfret values, the x and y detection bounds, the window to use for peak detection, and whether to show the fit
    output is the maximum residual of the single gaussian fit normalized to the fit amplitude
    '''
    newyvals=amfret[(acceptor>=startx) & (acceptor<=endx) & (amfret>=starty) & (amfret<=endy)]
    bins=np.linspace(starty,endy,65)
    bininc=(bins[1]-bins[0])
    xvals=bins[:-1]+0.5*bininc
    hist,_=np.histogram(newyvals,bins=bins)
    #return xvals,hist
    gausparams=fitGaus(xvals,hist)
    if(gausparams[1]>0.0):
        fit=gausFunc(xvals,*gausparams)
        if(showfit):
            plt.scatter(xvals,hist)
            plt.plot(xvals,fit)
            plt.xlabel('AmFRET')
            plt.ylabel('Frequency')
            plt.show()
        resid=hist-fit
        maxresid=resid[(np.abs(xvals-gausparams[2])>(peakwindow*gausparams[3]))].max()
        maxresid=maxresid/gausparams[1]
    else:
        maxresid=0.0
    return maxresid

def runPipeline(directory,name,outdir,roipath,minconc,maxconc,minamfret,maxamfret,
                mincells,startcrop,minbimodefrac=0.02,maxbimodefrac=0.95,showplots=False,geterrs=True,
               volRep=False,maccpercentile=98.0):
    '''
    runs the pipeline on a single file
    input is the directory, the file name, the output directory, the roi path, the minimum and maximum concentrations,
    the minimum and maximum amfret values, the minimum number of cells, the minimum crop value,
    the minimum and maximum bimodal fractions, whether to show plots, whether to get errors, whether to normalize by a volume reporter,
    and the maximum acceptor percentile cutoff
    output is the data frame with the results
    '''
    roidf=pd.read_csv(roipath)
    #load the fcs data
    chnames,columns,meta=importflowcyte.getFCSFile(directory+name)
    metadict={meta[0][i]:meta[1][i] for i in range(len(meta[0]))}
    #get specific metadata but set to blank if it doesn't exist
    well=metadict.get('WELLID','')
    plate=metadict.get('PLATEID','')
    fil=metadict.get('FIL','')

    #now calculate the acceptor and amfret data sets
    #find their desired column names
    shortname=name[:-4]

    col_names=['basename','datFile','well','plate','acceptor','c^2','Iter','baseline','amp','EC50',
            'alpha','xshift','EC50_errs','alpha_errs','totcells','fretcells','bimodal_metric','f_gate',
           'delta','delta_errs','accstdev','nfaccmean','nfaccstdev','faccmean','faccstdev','fretmean','fretstdev','orig_acc']
    output={'basename':shortname,'datFile':fil,'Well':well,'Plate':plate}
    if(columns is None or columns.shape[1]<mincells):
        for name in col_names[4:]:
            output[name]=0.0
        return output
    ncells=columns.shape[1]
    acccol=chnames.index(accname)
    fretcol=chnames.index(fretname)
    acceptor=columns[acccol]/1000000.0
    orig_acc=None
    amfret=columns[fretcol]/columns[acccol]
    if(volRep):
        if(volname in chnames):
            #here we do the volume reporter normalization
            volcol=chnames.index(volname)
            #keep a copy of the original acceptor values for stats purposes
            orig_acc=acceptor.copy()
            acceptor=columns[acccol]/columns[volcol]
        else:
            print("Volume reporter column not found in the fcs file", file=sys.stderr)
            return None

    #now get the amfret histogram
    histbins=importpw.get2DHistBins(4,minconc,maxconc,minamfret,maxamfret,True,False)
    pix,_,_=np.histogram2d(acceptor,amfret,histbins)
    maxhist=pix.flatten().max()
    histname=name[:-4]+'_hist.pw2'
    gatepoly=np.array([roidf['x'].values,roidf['y'].values])
    gatey=(256.0-gatepoly[1,4:])*(maxamfret-minamfret)/256.0+minamfret
    if(showplots):
        fig,ax=plt.subplots()
        ax.pcolormesh(histbins[0],histbins[1],pix.T,cmap=importpw.getNiceColormap(True))
        ax.plot(histbins[0],gatey,'k-')
        ax.set_xscale('log')
        plt.xlabel('Acceptor')
        plt.ylabel('AmFRET')
        plt.show()


    #ignore errors associated with log of 0 values
    with np.errstate(all='ignore'):
        xscale=256.0*(np.log(acceptor)-np.log(minconc))/(np.log(maxconc)-np.log(minconc))
    yscale=256.0-256.0*(amfret-minamfret)/(maxamfret-minamfret)
    gateindices=getGateIndices(gatepoly.T,xscale,yscale)
    plotindices=getRectIndices([0,0,256,256],xscale,yscale)
    gatestats=getStats(acceptor,amfret,plotindices,gateindices,orig_acc)
    accpercentiles1=[maccpercentile,25.0,50.0,75.0]
    accpercentiles=np.percentile(acceptor,accpercentiles1)
    uplim=accpercentiles[0]
    if(showplots):
        print('fitting upper limit = '+str(uplim), file=sys.stderr)

    #we already have the histogram pixels but need to pad and expand to 256 and flip vertically
    histpix=np.pad(pix.T,[[0,1],[0,1]],constant_values=0)
    histpix=np.repeat(np.repeat(histpix,4,axis=1),4,axis=0)
    histpix=np.flip(histpix,axis=0)
    xgrid,ygrid=np.meshgrid(range(256),range(256))
    xgrid=xgrid.flatten()
    ygrid=ygrid.flatten()
    fretneg=getGateIndices(gatepoly.T,xgrid,ygrid)
    mask=np.ones(histpix.shape)
    mask[ygrid[fretneg],xgrid[fretneg]]=0
    #mask=np.flip(mask,axis=0)
    fretpix=histpix*mask
    totpop=histpix.sum(axis=0)
    fretpop=fretpix.sum(axis=0)
    #divide by 16 because of 4 x 4 bins
    totcells=totpop.sum()/16.0
    fretcells=fretpop.sum()/16.0
    fracfret=np.array([fretpop[i]/totpop[i] if totpop[i]>0 else 0 for i in range(len(totpop))])
    fretfrac=fretcells/totcells
    #generate the x axis
    xvals=np.exp(np.linspace(np.log(minconc),np.log(maxconc),256,endpoint=False))
    gatefracplotname=name[:-4]+'_gatefraction.pw2'
    #bin and then crop the fret fraction profile
    newxvals=np.mean(np.reshape(xvals,(int(256/4),4)),axis=1)
    newfracfret=np.mean(np.reshape(fracfret,(int(256/4),4)),axis=1)
    goodrun=True
    if(uplim<startcrop):
        # we don't have any fittable data here
        goodrun=False
    newfracfret=newfracfret[(newxvals>startcrop) & (newxvals<uplim)]
    newxvals=newxvals[(newxvals>startcrop) & (newxvals<uplim)]
    #fit to a stretched exponential
    #if you want to fit the xshift parameter set the fixxshift parameter to false
    fixxshift=True
    params,fit,c2,errs=fitStretchedExp(newxvals,newfracfret,startcrop,uplim,fixxshift=fixxshift,geterrs=geterrs)
    fitname=name[:-4]+'_gatefraction_crop.pw2'
    print('stretched exp fitting params: '+str(params), file=sys.stderr)
    print('stretched exp fitting errs:'+str(errs), file=sys.stderr)
    if(goodrun and showplots):
        plt.plot(newxvals,newfracfret)
        plt.plot(newxvals,fit)
        plt.ylim(-0.1,1.1)
        plt.xscale('log')
        plt.xlabel('Acceptor')
        plt.ylabel('Fraction Assembled')
        plt.show()

    #if fretting fraction is between the preset limits, check for bimodality
    bimodemetric=0.0
    if(goodrun and fretfrac>=minbimodefrac and fretfrac<=maxbimodefrac):
        transwidth=params[0]/(params[1]*0.3466)
        transwinstart=params[0]-0.25*transwidth
        transwinend=params[0]+0.25*transwidth
        if(transwinstart<startcrop):
            transwinstart=startcrop
        bimodemetric=detect2DHistBiphasic(acceptor,amfret,transwinstart,transwinend,minamfret,maxamfret,1.0,showplots)

    delta=1.0/params[1]
    deltaerr=delta*delta*errs[1]

    #now set up the output and save the plots
    #use a dictionary to store the output
    output[col_names[4]]=gatestats[0]
    output[col_names[5]]=c2
    output[col_names[6]]=0
    output[col_names[7]]=0.0
    output[col_names[8]]=1.0
    for i in range(len(params)):
        output[col_names[i+9]]=params[i]
    if(len(params)<3):
        output[col_names[11]]=0.0
    output[col_names[12]]=errs[0]
    output[col_names[13]]=errs[1]
    output[col_names[14]]=totcells
    output[col_names[15]]=fretcells
    output[col_names[16]]=bimodemetric
    output[col_names[17]]=fretfrac
    output[col_names[18]]=delta
    output[col_names[19]]=deltaerr
    for i in range(8):
        output[col_names[20+i]]=gatestats[i+1]

    #now we need to output some files
    #first the amfret plot
    writepw.write2DHist(outdir+histname,acceptor,amfret,'Acceptor','AmFRET',limits=[minconc,maxconc,minamfret,maxamfret,0.0,maxhist],
                       logs=[True,False],binSize=4)
    #the gate fraction data
    writepw.writePW4(outdir+fitname,np.array([xvals]),np.array([fracfret]),'Acceptor','Fraction Assembled',
                    limits=[min(xvals),max(xvals),0.0,1.0],logs=[True,False])
    #now the fit
    if(goodrun):
        writepw.writePW4(outdir+fitname,np.array([newxvals,newxvals]),np.array([newfracfret,fit]),'Acceptor','Fraction Assembled',
                    limits=[min(newxvals),max(newxvals),0.0,1.0],logs=[True,False])
    #and finally the overview
    #fig=plt.Figure(figsize=(8,5))
    overviewname=name[:-4]+'_overview.png'
    fig,ax=plt.subplots(1,2,figsize=(12,5))
    ax[0].pcolormesh(histbins[0],histbins[1],pix.T,cmap=importpw.getNiceColormap(True))
    ax[0].plot(histbins[0],gatey,'k-')
    ax[0].set_xscale('log')
    ax[0].set(xlabel='Acceptor',ylabel='AmFRET')
    ax[1].plot(newxvals,newfracfret)
    if(goodrun): ax[1].plot(newxvals,fit)
    ax[1].set_xscale('log')
    ax[1].set_ylim(0.0,1.05)
    ax[1].set(xlabel='Acceptor',ylabel='Fraction Assembled')
    #plt.show()
    #plt.savefig(outdir+overviewname)
    #use the figure reference to stay thread safe
    fig.savefig(outdir+overviewname)
    #prevent this plot from showing
    plt.close(fig)
    return output

if __name__ == "__main__":
    if(len(sys.argv)>10):
        minbimodefrac=sys.argv[10]
        maxbimodefrac=sys.argv[11]
    else:
        minbidmodefrac=0.02
        maxbimodefrac=0.95
    outputs=[]
    flist=glob.glob('*.fcs')
    for fname in flist:
        output=runPipeline(sys.argv[1],fname,sys.argv[2],sys.argv[3],float(sys.argv[4]),float(sys.argv[5]),float(sys.argv[6]),float(sys.argv[7]),
            int(sys.argv[8]),int(sys.argv[9]),minbimodefrac,maxbimodefrac,showplots=False,geterrs=True)
        outputs.append(output)
    pd.DataFrame(outputs).to_csv(sys.argv[1]+"Stretched Exp Fits.csv",index=False)
