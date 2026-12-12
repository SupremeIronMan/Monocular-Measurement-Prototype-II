import sys, cv2, torch, numpy as np
from pathlib import Path

sys.path.insert(0, str(Path("models/Metric3D").resolve()))
from hubconf import metric3d_convnext_tiny

device = "cuda" if torch.cuda.is_available() else "cpu"
model = metric3d_convnext_tiny(pretrain=True).to(device).eval()

img = cv2.imread("C:/Users/nidhiraj/Documents/NestIQ_BE_Project/Monocular_Measurement_Prototype-II/datasets/HomeObjects3K/images/living_room_1002.jpg")
if img is None:
    raise FileNotFoundError("Update image path to your actual image")

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
h,w = img.shape[:2]
scale = min(544/h,1216/w)
img = cv2.resize(img,(int(w*scale),int(h*scale)))
rh,rw = img.shape[:2]
ph,pw = 544-rh,1216-rw
top,left = ph//2,pw//2
img = cv2.copyMakeBorder(img,top,ph-top,left,pw-left,
                         cv2.BORDER_CONSTANT,
                         value=[123.675,116.28,103.53])
mean=torch.tensor([123.675,116.28,103.53])[:,None,None]
std=torch.tensor([58.395,57.12,57.375])[:,None,None]
x=torch.from_numpy(img.transpose(2,0,1)).float()
x=((x-mean)/std).unsqueeze(0).to(device)

with torch.no_grad():
    pred,conf,out=model.inference({"input":x})

p=pred.squeeze().cpu().numpy()
print("RAW MODEL:",np.nanmin(p),np.nanmax(p),np.nanmean(p),np.nanstd(p))
p=p[top:p.shape[0]-(ph-top),left:p.shape[1]-(pw-left)]
print("CONTENT:",np.nanmin(p),np.nanmax(p),np.nanmean(p),np.nanstd(p))

