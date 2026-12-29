"""Contours in the native image. Only observed edges receive a green line."""
import cv2 as cv
import numpy as np

def plug(im):
    """Measure the sleeve and exposed metal separately from the dark fingers.
    The jaw exit is not the shoulder. Return no tip if the metal disappears."""
    scale=im.shape[1]/1920
    x0,y0=round(792*scale),round(228*scale)
    tile=im[y0:round(612*scale),x0:round(1072*scale)]
    if scale!=1:tile=cv.resize(tile,(280,384))
    g=cv.GaussianBlur(cv.cvtColor(tile,cv.COLOR_BGR2GRAY),(5,5),1.2).astype(float)
    # Locate both near-vertical, opposite-polarity walls. Fit their midline
    # so that lateral offset and a small in-grip lean are measured per grasp.
    strips=[]
    for y in range(103,199,6):
        v=g[y-2:y+3].mean(0)
        dv=np.gradient(v)
        left=np.argmax(dv[68:153])+68
        right=left+26+np.argmax(-dv[left+26:left+58])
        if not 29<=right-left<=54:continue
        if min(dv[left],-dv[right])<3:continue
        inside=np.median(v[left+5:right-4])
        outside=max(np.median(v[left-15:left-4]),np.median(v[right+4:right+15]))
        if inside-outside>35:strips.append([y,(left+right)*.5,right-left])
    if len(strips)<5:return None
    rows=np.asarray(strips)
    clean=rows[np.abs(rows[:,1]-np.median(rows[:,1]))<5]
    if len(clean)<5:return None
    slope,intercept=np.polyfit(clean[:,0],clean[:,1],1)
    width=np.median(clean[:,2])
    if abs(slope)>.19:return None
    def x(y):return intercept+slope*y
    yy=np.arange(g.shape[0])
    xx=np.rint(x(yy)).astype(int)
    def band(radius):
        return g[yy[:,None],np.clip(xx[:,None]+np.arange(-radius,radius+1),0,279)].mean(1)
    def smooth(a):
        return cv.GaussianBlur(a[:,None],(1,9),1.65).ravel()
    shaft=smooth(band(13));middle=smooth(band(7))
    gradient=np.gradient(shaft)
    top=30+int(np.argmax(gradient[30:166]))
    if gradient[top]<3.5:return None
    # Fixed connector proportions in the calibrated wrist view; refine the
    # actual sleeve-to-metal boundary and the tip independently.
    height=np.clip(3.17*width,111,117)
    joint=round(top+height)
    ids=np.arange(joint-8,joint+9)
    shoulder=int(ids[np.argmax(-gradient[ids]-.13*abs(ids-joint))])
    if -gradient[shoulder]<1.2:shoulder=joint
    # The metal length is fixed. Width varies with threshold and defocus.
    # Anchor the search to the measured sleeve, not a nearby aperture.
    nominal=shoulder+34
    dy=np.gradient(middle)
    ids=np.arange(nominal-8,nominal+10)
    lateral=(g[yy,xx-14]+g[yy,xx+14])*.5
    contrast=smooth(abs(middle-lateral))
    edge_score=abs(dy[ids])+.15*(contrast[ids-5]-contrast[ids+6])-.19*abs(ids-nominal)
    end=int(ids[np.argmax(edge_score)])
    # Fit narrow metal side edges. Prefer symmetric edges attached to the
    # sleeve; the adjacent dark socket is not the connector end.
    tips=[]
    for y in range(shoulder+6,end-3,3):
        v=np.gradient(g[y-2:y+3].mean(0))
        cen=x(y)
        for sign in (1,-1):
            l0=round(cen-.36*width);l1=round(cen-.13*width)
            r0=round(cen+.13*width);r1=round(cen+.36*width)
            l=l0+int(np.argmax(v[l0:l1]*sign))
            r=r0+int(np.argmax(-v[r0:r1]*sign))
            strength=min(v[l]*sign,-v[r]*sign)
            if strength>1.1 and abs((l+r)/2-cen)<.12*width and .31*width<r-l<.67*width:
                tips.append([(l+r)/2-cen,r-l])
    if abs(dy[end])<1.15:
        if len(tips)<4 or np.median(contrast[shoulder+7:end-5])<10:return None
        # Resolve low contrast against the two side bands. No endpoint is
        # returned from dimensions alone.
        drop=contrast[ids-5]-contrast[ids+6]
        if np.max(drop)<7:return None
        end=int(ids[np.argmax(drop-.45*abs(ids-nominal))])
    if len(tips)<2:
        # One edge can merge with the dark socket. Use the measured sleeve
        # centreline only when both transverse boundaries are still visible.
        if abs(dy[shoulder])<1.1 or abs(end-shoulder-33)>5 or abs(dy[end])<1.6:return None
        dx,metal=0.,.45*width
    else:dx,metal=np.median(tips,axis=0)
    L=x(shoulder)-.49*width;R=x(shoulder)+.49*width
    tl=x(top)-.46*width;tr=x(top)+.46*width
    nose=x(end)+dx
    points=np.array([[tl,top],[tr,top],[R,shoulder-4],[R-4,shoulder],
        [x(shoulder)+dx+metal/2,shoulder+1],[nose+metal/2,end-3],
        [nose+metal/2-3,end],[nose-metal/2+3,end],[nose-metal/2,end-3],
        [x(shoulder)+dx-metal/2,shoulder+1],[L+4,shoulder],[L,shoulder-4]])
    return points*scale+[x0,y0],np.array([x0+nose*scale,y0+end*scale])

def aperture(im,face):
    if face is None or not face.slot:return None
    # Warp the four marks to metric face axes. Trace the outer rim, including
    # the brighter tongue inside the dark contour, and project it back.
    dst=np.float32([[0,0],[78,0],[0,132],[78,132]])
    H=cv.getPerspectiveTransform(face.corners.astype('float32'),dst)
    xy=cv.perspectiveTransform(face.center.reshape(1,1,2),H).ravel()
    if np.linalg.norm(xy-[39,66])>10:return None
    face_im=cv.warpPerspective(im,H,(79,133))
    g=cv.cvtColor(face_im,cv.COLOR_BGR2GRAY)
    ring=np.vstack([g[22:42,12:67],g[92:112,12:67]])
    light=np.median(ring)
    if light<48 or np.percentile(ring,15)<.63*light or np.percentile(ring,85)>1.34*light:return None
    if np.median(cv.cvtColor(face_im,cv.COLOR_BGR2HSV)[15:118,10:69,1])>68:return None
    crop=g[40:93,20:59]
    threshold=light-max(13,(light-np.percentile(crop,3))*.32)
    mask=cv.morphologyEx(np.uint8(crop<threshold),cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,7)))
    contours=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    for c in sorted(contours,key=cv.contourArea,reverse=True):
        x,y,w,h=cv.boundingRect(c)
        if not (4<=w<=22 and 16<=h<=46 and h>w*1.35 and abs(x+w/2-19)<7 and abs(y+h/2-26)<8):continue
        hull=cv.convexHull(c).reshape(-1,2).astype(float)+[20,40]
        if len(hull)<4:continue
        return cv.perspectiveTransform(hull[None],np.linalg.inv(H))[0]
    return None

def green(im,points,width=2):
    if points is None:return
    pts=np.rint(points).astype('int32')
    cv.polylines(im,[pts],True,(0,72,14),width+1,cv.LINE_AA)
    cv.polylines(im,[pts],True,(45,255,43),width,cv.LINE_AA)
