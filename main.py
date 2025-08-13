import cv2
from simple_facerec import SimpleFacerec
sfr=SimpleFacerec()
sfr.load_encoding_images("F:\ASHAY\Dev\source code\images")


cap=cv2.VideoCapture("F:\ASHAY\Dev\source code\images")
while True:
    ret, frame=cap.read()
    face_locations, face_names = sfr.detect_known_faces(frame)
    for face_loc, name in zip(face_locations,face_names):
        print(face_loc)

    cv2.imshow("Frame",frame)
    key=cv2.waitKey(1)
    if key==27:
        break
cap.release()
cv2.destroyAllWindows()