import os, argparse, torch, cv2
from torchvision import models

def load_model(weights='models/mbv2_best_model.pth', device='cpu'):
    mbv2 = models.mobilenet_v2(pretrained=True)
    in_features = mbv2.classifier[1].in_features
    mbv2.classifier[1] = torch.nn.Linear(in_features, 2)
    mbv2.load_state_dict(torch.load(weights, map_location=torch.device(device)))
    mbv2.eval().to(device)
    return mbv2

# Preprocessing copied verbatim from predict_mbv2.py
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
STD  = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)

def predict(model, path, device='cpu'):
    ori = cv2.imread(str(path))
    if ori is None:                      # unreadable / not an image
        return None
    img = cv2.cvtColor(ori, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (500, 500))
    img = torch.tensor(img).permute(2,0,1).float() / 255.0
    img = (img - MEAN) / STD
    img = img.unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(img)
        pred = int(torch.argmax(out).item())
    return 'day' if pred == 0 else 'night'    # index 0 = Day, 1 = Night

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--day_dir', required=True)
    ap.add_argument('--night_dir', required=True)
    ap.add_argument('--weights', default='models/mbv2_best_model.pth')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(args.weights, device)
    exts = ('.jpg','.jpeg','.png','.tif','.tiff','.bmp')

    n_day=tp_day=n_night=tp_night=skipped=0
    wrong=[]
    for label, d in (('day', args.day_dir), ('night', args.night_dir)):
        for f in sorted(os.listdir(d)):
            if not f.lower().endswith(exts):
                continue
            pred = predict(model, os.path.join(d, f), device)
            if pred is None:
                skipped += 1; continue
            if label=='day':
                n_day+=1;  tp_day+=(pred=='day')
            else:
                n_night+=1; tp_night+=(pred=='night')
            if pred!=label:
                wrong.append(f"  {label:5s} -> {pred:5s}  {f}")

    total=n_day+n_night; correct=tp_day+tp_night
    false_day = n_night - tp_night
    print("\n================= RESULTS =================")
    print(f"Device: {device}")
    print(f"Day   : {n_day:4d} imgs | correct {tp_day:4d} | recall {tp_day/max(n_day,1):.3f}")
    print(f"Night : {n_night:4d} imgs | correct {tp_night:4d} | recall {tp_night/max(n_night,1):.3f}")
    print(f"Overall accuracy : {correct}/{total} = {correct/max(total,1):.4f}")
    print(f"FALSE-DAY rate   : {false_day}/{n_night} = {false_day/max(n_night,1):.4f}"
          f"   (night wrongly called day -- the costly error)")
    if skipped: print(f"Skipped unreadable files: {skipped}")
    print("==========================================")
    if wrong:
        print(f"\nMisclassified ({len(wrong)}):")
        print("\n".join(wrong[:50]))

if __name__ == '__main__':
    main()