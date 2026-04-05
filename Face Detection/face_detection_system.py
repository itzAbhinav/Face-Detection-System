import cv2 

data = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

face = cv2.VideoCapture(0)

while True:
    rec,img = face.read()
    grey = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    detect = data.detectMultiScale(grey,1.3,6)

    for (x,y,w,h) in detect:
        cv2.rectangle(img,(x,y),(x+w,y+h),(0,0,255),10)
    
    cv2.imshow('Face_Detection',img)
    time = cv2.waitKey(40) & 0xff
    if time == 40:
        break

face.release()
cv2.destroyAllWindows()
