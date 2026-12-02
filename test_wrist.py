# test_wrist_cv.py
import cv2, time
DEV = "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._USB_2.0_Camera_SN0001-video-index0"
cap = cv2.VideoCapture(DEV, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)
fcc = int(cap.get(cv2.CAP_PROP_FOURCC))
print("format:", "".join(chr((fcc >> 8 * i) & 0xFF) for i in range(4)),
      int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x", int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
good = bad = 0; worst = 0; t0 = last = time.time()
while time.time() - t0 < 10:                        # stop after 10 s, whatever happens
    ok, f = cap.read()
    now = time.time(); worst = max(worst, now - last); last = now
    if ok: good += 1
    else:  bad += 1
print("good %d  failed %d  ->  %.1f fps   worst gap %.2f s" % (good, bad, good / (now - t0), worst))
