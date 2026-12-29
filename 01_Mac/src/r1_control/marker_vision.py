"""Coarse global RGB proposals for the marker and two sheets."""
import cv2 as cv
import numpy as np


def contour_candidates(mask, mode):
    return cv.findContours(mask, mode, cv.CHAIN_APPROX_SIMPLE)[0]


def locate(frame, settings, *, marker_required=True, need_four=True):
    if frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
        raise ValueError("全局相机图像须为原始 640×480 BGR")
    if "template_model" in settings:
        from .marker_teaching import single_sheet
        result = single_sheet(frame, settings, need_four=need_four)
        if marker_required:
            result.update(marker_from_global(frame, settings))
        return result
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    white = cv.inRange(hsv, (0, 0, 155), (179, 65, 255))
    white = cv.morphologyEx(white, cv.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    papers = []
    for contour in contour_candidates(white, cv.RETR_EXTERNAL):
        area = cv.contourArea(contour)
        if not 2500 <= area <= 130000:
            continue
        polygon = cv.approxPolyDP(contour, .035 * cv.arcLength(contour, True), True)
        if len(polygon) == 4 and cv.isContourConvex(polygon):
            papers.append(polygon)
    if len(papers) != 2:
        raise ValueError(f"需要两个独立纸面候选，当前识别到 {len(papers)} 个")

    radius_min, radius_max = settings["circle_radius_px"]
    result = {}
    for side, paper in zip(("left", "right"), sorted(papers, key=lambda p: p[:, 0, 0].mean())):
        mask = np.zeros_like(gray)
        cv.fillConvexPoly(mask, paper[:, 0], 255)
        mask = cv.erode(mask, np.ones((9, 9), np.uint8))
        dark = ((gray < 110) & (mask > 0)).astype(np.uint8) * 255
        centers = []
        contours, hierarchy = cv.findContours(dark, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
        if hierarchy is not None:
            for index, contour in enumerate(contours):
                if hierarchy[0, index, 3] >= 0 or hierarchy[0, index, 2] < 0:
                    continue
                uv, radius = cv.minEnclosingCircle(contour)
                if not radius_min <= radius <= radius_max or len(contour) < 5:
                    continue
                (_, _), (width, height), _ = cv.fitEllipse(contour)
                if max(width, height) > 2 * min(width, height):
                    continue
                if cv.contourArea(contour) >= .42 * np.pi * radius**2:
                    centers.append(list(uv))
        result[side] = dict(paper_polygon_px=paper[:, 0].tolist(),
                            paper_z_mm=settings[side]["paper_z_mm"],
                            centers_px=sorted(centers, key=lambda uv: (uv[1], uv[0])))

    if not marker_required:
        return result
    result.update(marker_from_global(frame, settings))
    return result


def marker_from_global(frame, settings):
    cap = np.asarray(settings["cap_reference_px"], dtype=float)
    if "marker_search_radius_px" in settings:
        return marker_around_cap(frame, cap, int(settings["marker_search_radius_px"]),
                                 settings.get("marker_workspace_px"))
    ends = marker_ends(frame, settings["marker_hsv_range"], settings.get("marker_roi"))
    distances = [np.linalg.norm(end - cap) for end in ends]
    if abs(distances[0] - distances[1]) < 5:
        raise ValueError("笔帽参考位置无法区分笔杆两端")
    tip, rear = sorted(ends, key=lambda end: np.linalg.norm(end - cap))
    return dict(tip_px=tip.tolist(), rear_px=rear.tolist())


def marker_around_cap(frame, cap, radius, workspace=None):
    """Group oriented rod silhouettes by their end near the current holder."""
    height, width = frame.shape[:2]
    start = np.maximum(0, np.floor(cap-radius)).astype(int)
    stop = np.minimum([width,height], np.ceil(cap+radius+1)).astype(int)
    x,y = start
    gray = cv.cvtColor(frame[y:stop[1],x:stop[0]],cv.COLOR_BGR2GRAY)
    if workspace is not None:
        # This is the full support area to the left of the paper, not the
        # neighborhood of one historical cap pixel.
        a,b,c,d=map(int,workspace)
        start = np.minimum(start,[a,b])
        stop = np.maximum(stop,[c,d])
        x,y = start
        gray = cv.cvtColor(frame[y:stop[1],x:stop[0]],cv.COLOR_BGR2GRAY)
    clusters = []
    for level in (45, 58, 73, 92, 111, 126):
        mask = cv.morphologyEx((gray<level).astype(np.uint8)*255,cv.MORPH_CLOSE,
                               np.ones((3,3),np.uint8))
        for contour in contour_candidates(mask,cv.RETR_EXTERNAL):
            left,top,w,h=cv.boundingRect(contour)
            if left==0 or top==0 or left+w==gray.shape[1] or top+h==gray.shape[0]:
                continue
            position,dimensions,angle = cv.minAreaRect(contour)
            short,long = sorted(dimensions)
            if not (2.2 <= short <= 16 and (15 if workspace else 21) <= long <= radius-2 and long >= 2.35*short):
                continue
            if cv.contourArea(contour) < (.29 if long<26 else .34)*long*short:
                continue
            corners = cv.boxPoints((position,dimensions,angle)) + start
            if np.linalg.norm(corners[0]-corners[1]) > np.linalg.norm(corners[1]-corners[2]):
                corners=np.roll(corners,1,axis=0)
            near,far = sorted(((corners[0]+corners[1])/2,(corners[2]+corners[3])/2),
                              key=lambda end:np.linalg.norm(end-cap))
            distance = np.linalg.norm(near-cap)
            anchored = distance<=24 and np.linalg.norm(far-cap)-distance>=14
            if not anchored:
                if workspace is None:
                    continue
                near,far = sorted((near,far),key=lambda end:-end[1])
                if (near[1]-far[1] < 9 or near[1] < 275 or
                        not all(a<=p[0]<c and b<=p[1]<d for p in (near,far))):
                    continue
                distance = np.linalg.norm(near-cap)*.09+21
            item = (level,near,far,corners,float(distance))
            for cluster in clusters:
                other=cluster[0]
                if np.linalg.norm(near-other[1])<=9 and np.linalg.norm(far-other[2])<=13:
                    cluster.append(item)
                    break
            else:
                clusters.append([item])
    candidates=[]
    for cluster in clusters:
        support=len({entry[0] for entry in cluster})
        if support<2:
            continue
        near=np.median([item[1] for item in cluster],axis=0)
        far=np.median([item[2] for item in cluster],axis=0)
        _,_,_,corners,distance=min(cluster,key=lambda item:abs(item[0]-68))
        score=distance - 3.2*support - .04*np.linalg.norm(far-near)
        candidates.append((score,near,far,corners))
    candidates.sort(key=lambda item:item[0])
    if not candidates or (len(candidates)>1 and candidates[1][0]-candidates[0][0]<4):
        raise ValueError("笔帽附近未确认唯一笔杆")
    _,near,far,corners=candidates[0]
    return dict(tip_px=near.tolist(),rear_px=far.tolist(),marker_polygon_px=corners.tolist())


def marker_ends(frame, hsv_range, roi=None):
    origin = np.zeros(2)
    if roi is not None:
        u0, v0, u1, v1 = map(int, roi)
        if not 0 <= u0 < u1 <= frame.shape[1] or not 0 <= v0 < v1 <= frame.shape[0]:
            raise ValueError("笔杆搜索区域无效")
        frame = frame[v0:v1, u0:u1]
        origin = np.array([u0, v0])
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    low, high = hsv_range
    marker = cv.inRange(hsv, np.asarray(low, dtype=np.uint8), np.asarray(high, dtype=np.uint8))
    bodies = []
    for contour in contour_candidates(marker, cv.RETR_EXTERNAL):
        (_, _), (width, height), _ = rect = cv.minAreaRect(contour)
        if min(width, height) >= 3 and max(width, height) >= 4 * min(width, height):
            bodies.append(cv.boxPoints(rect))
    if len(bodies) != 1:
        raise ValueError(f"需要唯一笔杆候选，当前识别到 {len(bodies)} 个")
    points = bodies[0]
    if np.linalg.norm(points[1] - points[0]) > np.linalg.norm(points[2] - points[1]):
        points = np.roll(points, 1, axis=0)
    ends = [(points[0] + points[1]) / 2, (points[2] + points[3]) / 2]
    return [p + origin for p in ends]


def wrist_circle_pixel(frame, prediction, *, small=False):
    """Find a closed ink contour near the projected center of a known paper circle."""
    u, v = np.rint(prediction).astype(int)
    margin = 9 if small else 20
    if not (margin <= u < 640-margin and margin <= v < 360-margin):
        raise ValueError("纸圈超出腕部相机复核区")
    x, y = max(0, u-85), max(0, v-85)
    crop = cv.cvtColor(frame[y:v+86, x:u+86], cv.COLOR_BGR2GRAY)
    contrast = cv.GaussianBlur(crop, (0, 0), 4).astype(float) - crop
    mask = (contrast > (6 if small else 9)).astype(np.uint8) * 255
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, hierarchy = cv.findContours(mask, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    matches = []
    if hierarchy is not None:
        for i, contour in enumerate(contours):
            if hierarchy[0, i, 3] >= 0 or hierarchy[0, i, 2] < 0 or len(contour) < 5:
                continue
            (ux, vy), (width, height), _ = cv.fitEllipse(contour)
            center = np.array([ux+x, vy+y])
            if ((4.5 if small else 8) <= min(width, height) and max(width, height) <= 164 and
                    max(width, height) <= 2 * min(width, height)
                    and np.linalg.norm(center - [u, v]) < 18):
                matches.append(center)
    if len(matches)==1:
        return matches[0]
    if not matches and small:
        partial=partial_wrist_circle(frame,(u,v))
        if partial is not None:
            return partial
    raise ValueError("腕部未确认唯一近邻纸圈")


def partial_wrist_circle(frame,center):
    """Accept a mostly visible arc when the point or jaws hide a small seam."""
    u,v=center
    left,top=max(0,u-94),max(0,v-94)
    region=cv.cvtColor(frame[top:v+95,left:u+95],cv.COLOR_BGR2GRAY)
    smooth=cv.GaussianBlur(region,(5,5),1.1)
    found=cv.HoughCircles(smooth,cv.HOUGH_GRADIENT,1.1,28,param1=70,param2=22,
                          minRadius=10,maxRadius=78)
    if found is None:
        return None
    edge=cv.Canny(smooth,30,70)
    phi=np.linspace(0,2*np.pi,72,endpoint=False)
    ray=np.column_stack((np.cos(phi),np.sin(phi)))
    candidates=[]
    for x,y,radius in found[0]:
        point=np.array([x+left,y+top])
        if np.linalg.norm(point-center)>17:
            continue
        coords=np.rint([x,y]+(radius+np.arange(-6,7)[:,None,None])*ray[None]).astype(int)
        valid=(coords[:,:,0]>=0)&(coords[:,:,0]<edge.shape[1])&(coords[:,:,1]>=0)&(coords[:,:,1]<edge.shape[0])
        vals=np.zeros(valid.shape,dtype=bool)
        vals[valid]=edge[coords[:,:,1][valid],coords[:,:,0][valid]]>0
        sectors=vals.any(axis=0).reshape(8,9).sum(axis=1)
        if np.count_nonzero(sectors>=4)>=5 and sectors.sum()>=38:
            candidates.append(point)
    return candidates[0] if len(candidates)==1 else None


def upright_top_pixel(frame, prediction):
    """Prefer a repeatable dark pen top under multiple exposure thresholds."""
    expected = np.asarray(prediction, dtype=float)
    u, v = np.rint(expected).astype(int)
    x, y = max(0, u-100), max(0, v-92)
    crop = cv.cvtColor(frame[y:v+93, x:u+101], cv.COLOR_BGR2GRAY)
    clusters = []
    for level in (35, 50, 65, 85):
        contours = contour_candidates((crop < level).astype(np.uint8)*255, cv.RETR_EXTERNAL)
        for contour in contours:
            if len(contour) < 5:
                continue
            (cx,cy),(width,height),_ = cv.fitEllipse(contour)
            center = np.array([cx+x, cy+y])
            if not (6 <= min(width,height) and max(width,height) <= 69
                    and max(width,height) <= 2.8*min(width,height)
                    and np.linalg.norm(center-expected)<=83):
                continue
            cx_i,cy_i=np.rint([cx,cy]).astype(int)
            if not (0 <= cx_i < crop.shape[1] and 0 <= cy_i < crop.shape[0]) or crop[cy_i,cx_i] >= level:
                continue
            for hits in clusters:
                if np.linalg.norm(hits[0][1]-center)<=8:
                    hits.append((level,center))
                    break
            else:
                clusters.append([(level,center)])
    candidates = []
    for hits in clusters:
        levels = {level for level,_ in hits}
        if len(levels)>=2:
            center = np.median([p for _,p in hits],axis=0)
            score = np.linalg.norm(center-expected) - 16*len(levels) + .28*min(levels)
            candidates.append((score,center))
    candidates.sort(key=lambda item:item[0])
    if not candidates or (len(candidates)>1 and candidates[1][0]-candidates[0][0]<5):
        raise ValueError("腕部暂未可靠识别竖直笔顶")
    return candidates[0][1]


def close_pen_top_pixel(frame, expected, *, min_radius=25):
    """Find the dark circular end even when it joins a dark gripper silhouette."""
    gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    expected=np.asarray(expected,dtype=float)
    height,width=gray.shape
    candidates=[]
    angles=np.linspace(0,2*np.pi,48,endpoint=False)
    unit=np.column_stack((np.cos(angles),np.sin(angles)))
    for cut in (35,50,65):
        distance=cv.distanceTransform((gray<cut).astype(np.uint8),cv.DIST_L2,5)
        maxima=cv.dilate(distance,np.ones((19,19),np.uint8))
        ys,xs=np.nonzero((distance==maxima)&(distance>=min_radius)&(distance<=84))
        for y,x in zip(ys,xs):
            center=np.array([x,y])
            radius=float(distance[y,x])
            if np.linalg.norm(center-expected)>160 or min(x,y,width-1-x,height-1-y) < radius:
                continue
            outside=np.rint(center+1.18*radius*unit).astype(int)
            inside=(outside[:,0]>=0)&(outside[:,0]<width)&(outside[:,1]>=0)&(outside[:,1]<height)
            pixels=outside[inside]
            if len(pixels)<36:
                continue
            exposed=np.mean(gray[pixels[:,1],pixels[:,0]] > cut+12)
            if exposed<.37:
                continue
            score=radius*.8+exposed*26.-.13*np.linalg.norm(center-expected)
            for cluster in candidates:
                if np.linalg.norm(cluster[0][2]-center)<=12:
                    cluster.append((cut,score,center))
                    break
            else:
                candidates.append([(cut,score,center)])
    if not candidates:
        raise ValueError("腕部近距画面未确认笔顶")
    ranked=[]
    for cluster in candidates:
        repeated=len({entry[0] for entry in cluster})
        score=max(entry[1] for entry in cluster)+7.*(repeated-1)
        center=np.median([entry[2] for entry in cluster],axis=0)
        ranked.append((score,center))
    ranked.sort(key=lambda item:item[0],reverse=True)
    score,center=ranked[0]
    if any(v>=score-5 and np.linalg.norm(center-p)>22 for v,p in ranked[1:]):
        raise ValueError("腕部近距画面有多个笔顶候选")
    return center


def visible_pen_tip_pixel(frame, predicted_tip, shaft_pixel):
    """Look for a narrow dark terminal extending beyond the modeled shaft."""
    gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    tip=np.asarray(predicted_tip,dtype=float)
    direction=np.asarray(shaft_pixel,dtype=float)-tip
    length=np.linalg.norm(direction)
    if length<12.:
        raise ValueError("笔尖到笔杆的投影距离过小")
    direction/=length
    across=np.array([-direction[1],direction[0]])
    positions=np.arange(-15.,19.)
    centers=tip+positions[:,None]*direction
    coordinates=centers[:,None]+np.array([-3.,-1.,0.,1.,3.])[None,:,None]*across
    xy=np.rint(coordinates).astype(int)
    h,w=gray.shape
    if not ((xy[...,0]>=0)&(xy[...,0]<w)&(xy[...,1]>=0)&(xy[...,1]<h)).all():
        raise ValueError("笔尖复核区超出腕部画面")
    lum=np.median(gray[xy[...,1],xy[...,0]],axis=1)
    contrast=[]
    for i in range(4,len(lum)-5):
        outside=np.mean(lum[i-4:i])
        inside=np.mean(lum[i+1:i+6])
        if inside <= min(160., .79*outside) and outside-inside >= 20:
            contrast.append((outside-inside-.8*abs(positions[i]),i))
    if not contrast:
        raise ValueError("未看到独立的笔尖端点")
    score,i=max(contrast)
    return centers[i]


def shaft_band_pixels(frame, reference, widths):
    """Measure three or more shaft cross-sections; neither endpoint is required."""
    gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    reference=np.asarray(reference,dtype=float)
    widths=np.asarray(widths,dtype=float)
    axis=reference[-1]-reference[0]
    span=np.linalg.norm(axis)
    if span<9.:
        raise ValueError("腕部可观测的笔身投影太短")
    across=np.array([-axis[1],axis[0]])/span
    half=int(np.clip(np.max(widths)*2.25,35,100))
    grid=np.arange(-half,half+1)
    xy=reference[:,None,:]+grid[None,:,None]*across
    # Interpolation is local to each cross-section. Discard image-edge entries
    # below instead of inventing grayscale observations outside the sensor.
    signal=cv.remap(gray,xy[:,:,0].astype(np.float32),xy[:,:,1].astype(np.float32),
                    cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    height,width=gray.shape
    valid=(xy[:,:,0]>=1)&(xy[:,:,0]<width-1)&(xy[:,:,1]>=1)&(xy[:,:,1]<height-1)
    picked=[]
    for index,(row,good,size) in enumerate(zip(signal,valid,widths,strict=True)):
        if np.count_nonzero(good)<max(25,size*2):
            continue
        cutoff=min(145.,float(np.percentile(row[good],77))*.84)
        tissue=((row<cutoff)&good).astype(np.uint8)
        tissue=cv.morphologyEx(tissue[None,:],cv.MORPH_CLOSE,np.ones((1,5),np.uint8))[0]
        runs=np.flatnonzero(np.diff(np.r_[0,tissue,0]))
        matches=[]
        for a,b in runs.reshape(-1,2):
            length=b-a
            pad=max(4,round(min(size*.28,10.)))
            if not (.38*size<=length<=1.65*size and a>=pad and b+pad<len(row)
                    and good[a-pad:b+pad].all()):
                continue
            value=np.median(row[a:b])
            contrast=min(np.median(row[a-pad:a]),np.median(row[b:b+pad]))-value
            if contrast<16.:
                continue
            shift=(a+b-1)*.5-half
            rank=contrast-.7*abs(shift)-.7*abs(length-size)
            matches.append((rank,shift))
        if matches:
            picked.append((index,max(matches)[1]))
    if len(picked)<3:
        raise ValueError("腕部未看清足够的夹持笔身")
    ids=np.array([i for i,_ in picked])
    shifts=np.array([v for _,v in picked])
    center=np.median(shifts)
    kept=np.abs(shifts-center)<=max(10.,.8*float(np.median(widths[ids])))
    if kept.sum()<3:
        raise ValueError("腕部笔身边缘仍不一致")
    return ids[kept],reference[ids[kept]]+shifts[kept,None]*across


def shaft_in_jaw_opening(frame):
    """Observe the rod inside the measured projected opening, without its ends."""
    from jaw_image import aperture
    jaw=aperture(frame)
    if jaw is None:
        raise ValueError("腕部未同时确认两侧夹指")
    gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    left,right=jaw["boundaries_px"]
    width=right-left
    # The aperture is measured at row 108. Inspect nearby parallel sections,
    # trimming the edges so the fingers themselves do not become rod candidates.
    pad=max(7.,.14*width)
    x0,x1=int(np.ceil(left+pad)),int(np.floor(right-pad))
    if x1-x0<24:
        raise ValueError("腕部夹指开口没有足够的可见笔身区域")
    tracks=[]
    for y in range(48,127,6):
        row=gray[y,x0:x1]
        cutoff=min(122.,.78*float(np.percentile(row,76)))
        dark=(row<cutoff).astype(np.uint8)
        dark=cv.morphologyEx(dark[None,:],cv.MORPH_CLOSE,np.ones((1,3),np.uint8))[0]
        for start,end in np.flatnonzero(np.diff(np.r_[0,dark,0])).reshape(-1,2):
            length=end-start
            fringe=4
            if not (7<=length<=min(52.,width*.36) and start>=fringe and end+fringe<=len(row)):
                continue
            tone=float(np.median(row[start:end]))
            if min(np.median(row[start-fringe:start]),np.median(row[end:end+fringe]))-tone<14:
                continue
            center=x0+.5*(start+end)
            eligible=[track for track in tracks if 0<y-track[-1][1]<=18
                      and abs(center-track[-1][0])<=.6*(y-track[-1][1])+5.]
            if eligible:
                min(eligible,key=lambda t:abs(t[-1][0]-center)).append((center,y))
            else:
                tracks.append([(center,y)])
    accepted=[track for track in tracks if len(track)>=7 and track[-1][1]-track[0][1]>=36]
    if len(accepted)!=1:
        raise ValueError("腕部开口内尚未确认连续、唯一的笔身")
    return np.array(accepted[0],dtype=float)


def near_foreground_overlap(frame):
    """An oversized dark terminal occurs in the working gap at very short range.

    This signal only requests a different viewing position. It never confirms
    a grasp, the identity of the foreground object, or clearance to close.
    """
    gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    if gray.shape!=(360,640):
        return False
    distance=cv.distanceTransform((gray<55).astype(np.uint8),cv.DIST_L2,5)
    return bool(np.max(distance[48:215,210:432])>=47.)
