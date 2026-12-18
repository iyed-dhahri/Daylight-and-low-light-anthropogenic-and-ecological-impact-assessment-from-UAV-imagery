import cv2
import numpy as np
import os
import glob
from tqdm import tqdm

def process_day_to_night_trad(img_cv):
    """Méthode de filtrage traditionnelle (Jour -> Nuit)"""
    # 1. Contraste et Luminosité
    alpha = 0.6  
    beta = -20   
    img_dark = cv2.convertScaleAbs(img_cv, alpha=alpha, beta=beta)

    # 2. Filtre Bleu
    img_float = img_dark.astype(np.float32)
    img_float[:,:,0] *= 1.1   # Bleu augmenté
    img_float[:,:,1] *= 0.9   # Vert réduit
    img_float[:,:,2] *= 0.8   # Rouge réduit

    # 3. Vignettage (Assombrir les bords)
    rows, cols, _ = img_float.shape
    X_kernel = cv2.getGaussianKernel(cols, cols/2)
    Y_kernel = cv2.getGaussianKernel(rows, rows/2)
    kernel = Y_kernel * X_kernel.T
    mask_factor = kernel / np.max(kernel) 

    for i in range(3):
        img_float[:,:,i] = np.multiply(img_float[:,:,i], mask_factor)

    return np.clip(img_float, 0, 255).astype(np.uint8)

def process_night_to_day_trad(img_cv):
    """Méthode de filtrage traditionnelle (Nuit -> Jour)"""
    # 1. Contraste et Luminosité
    alpha = 1.3  
    beta = 50    
    img_processed = cv2.convertScaleAbs(img_cv, alpha=alpha, beta=beta)

    # 2. Teintes chaudes
    img_float = img_processed.astype(np.float32)
    img_float[:,:,0] *= 0.9  
    img_float[:,:,1] *= 1.0  
    img_float[:,:,2] *= 1.1  

    # 3. Vignettage inversé (Correction du bug mathématique)
    # Pour éclaircir les bords, on inverse le masque gaussien
    rows, cols, _ = img_float.shape
    X_kernel = cv2.getGaussianKernel(cols, cols/2)
    Y_kernel = cv2.getGaussianKernel(rows, rows/2)
    kernel = Y_kernel * X_kernel.T
    
    # Centre = 1.0, Bords = faibles. 
    # Inversion : Centre = 1.0, Bords = > 1.0 (éclaircissement)
    normalized_kernel = kernel / np.max(kernel)
    inverse_mask = 1.0 + (1.0 - normalized_kernel) * 0.5 # Boost de 50% sur les bords max

    for i in range(3):
        img_float[:,:,i] = np.multiply(img_float[:,:,i], inverse_mask)

    return np.clip(img_float, 0, 255).astype(np.uint8)

def batch_process(input_dir, output_dir, mode="day2night"):
    os.makedirs(output_dir, exist_ok=True)
    images = glob.glob(os.path.join(input_dir, "*.png")) + glob.glob(os.path.join(input_dir, "*.PNG")) + glob.glob(os.path.join(input_dir, "*.jpg")) + glob.glob(os.path.join(input_dir, "*.JPG"))
    
    print(f"Lancement du traitement ({mode}) sur {len(images)} images...")
    
    for img_path in tqdm(images):
        filename = os.path.basename(img_path)
        img = cv2.imread(img_path)
        
        if img is None:
            continue
            
        if mode == "day2night":
            result = process_day_to_night_trad(img)
            out_name = f"trad_night_{filename}"
        else:
            result = process_night_to_day_trad(img)
            out_name = f"trad_day_{filename}"
            
        cv2.imwrite(os.path.join(output_dir, out_name), result)

if __name__ == "__main__":
    # --- VOS CHEMINS ---
    DAY_TRAIN_DIR = r"../KinD/test"
    TRAD_NIGHT_OUT = r"data_trad/test_trad"
    
    # 1. Générer le dataset Nuit Traditionnel (Baseline)
    batch_process(DAY_TRAIN_DIR, TRAD_NIGHT_OUT, mode="day2night")
    
    # 2. Vous pouvez aussi tester le cycle inverse si besoin
    #batch_process(TRAD_NIGHT_OUT, r"kust4k_day_trad", mode="night2day")