"""Optional paper correction for dark strokes on light backgrounds."""
import cv2
import numpy as np
from .threshold import threshold_image
from .normalize import normalize_signature
from .crop import crop_signature


def photo_mask(gray):
    if max(gray.shape) > 1400:
        scale = 1400/max(gray.shape)
        gray = cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    if min(gray.shape) < 31:
        raise ValueError("Choose a larger crop.")
    # A tilted sheet on white backing can provide a better angle than pen strokes.
    paper = (gray < 250).astype(np.uint8)
    if .3 < paper.mean() < .95:
        poly = cv2.findNonZero(paper)
        origin, dims, tilt = cv2.minAreaRect(poly)
        rectangularity = len(poly)/max(1, dims[0]*dims[1])
        if tilt > 45:
            tilt -= 90
        if rectangularity > .86 and 2 < abs(tilt) <= 18:
            w,h = (round(n) for n in sorted(dims, reverse=True))
            if w < 64 or h < 64:
                raise ValueError("Select a larger sheet.")
            matrix = cv2.getRotationMatrix2D(origin,tilt,1)
            matrix[:,2] += np.array([w/2,h/2])-origin
            gray = cv2.warpAffine(gray,matrix,(w,h),borderMode=cv2.BORDER_REPLICATE)[6:-6,6:-6]
    # Suppress edges of paper by requiring local contrast on opposing sides.
    ink = threshold_image(gray, method="adaptive")
    radius = max(4, min(18, round(min(gray.shape)*.04)))
    pad = np.pad(gray, radius, mode="edge")
    h,w = gray.shape
    support = np.zeros_like(gray)
    for i,j in ((radius,0),(0,radius),(radius,radius),(radius,-radius)):
        def side(a,b):
            return pad[radius+a:radius+a+h,radius+b:radius+b+w]
        support |= cv2.subtract(np.minimum(side(i,j),side(-i,-j)),gray) >= 15
    ink[support == 0] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    valid = stats[:, cv2.CC_STAT_AREA] >= max(8, int(stats[1:,cv2.CC_STAT_AREA].max(initial=0)*0.003))
    ink[~valid[labels]] = 0
    points = cv2.findNonZero(ink)
    if points is None or len(points) < 24 or len(points) > ink.size*.42:
        raise ValueError("Select one dark signature on light paper.")
    center, (width,height), angle = cv2.minAreaRect(points)
    if angle > 45:
        angle -= 90
    if abs(angle) < 3 or abs(angle) > 18 or max(width,height) < 1.7*min(width,height):
        angle = 0
    if angle:
        mat = cv2.getRotationMatrix2D(center, angle, 1)
        frame = cv2.transform(cv2.boxPoints(cv2.minAreaRect(points))[None],mat)[0]
        mat[:,2] += 2 - frame.min(axis=0)
        size = tuple(int(v)+6 for v in np.ptp(frame,axis=0))
        if size[0]*size[1] > 12000000:
            raise ValueError("Choose a smaller crop.")
        ink = cv2.warpAffine(ink,mat,size,flags=cv2.INTER_NEAREST)
    cropped = crop_signature(ink)
    if min(cropped.shape)<18:
        raise ValueError("Too little ink. Choose a larger sample.")
    return normalize_signature(cropped)
