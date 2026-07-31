# Importing OpenCV library
import cv2

# Load the Haar Cascade classifier 
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

# Open the webcam for live video feed
web = cv2.VideoCapture(0)

while True:
    ret, frame = web.read()
    if not ret:
        break
    # Convert Frame to Grayscale
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    
    # Face Detect
    face = face_cascade.detectMultiScale(
        gray,
        scaleFactor = 1.1,
        minNeighbors = 10,
        minSize = (30,30)
    )
    
    # Draw Rectangle around detected face
    for (x,y,w,h) in face:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
        
        # Cropping out Frame and Grayscale Frame to detect Eye
        roi_color = frame[y:y+h, x:x+w]
        roi_gray = gray[y:y+h, x:x+w]
        
        # Eye Detect
        eye = eye_cascade.detectMultiScale(
            roi_gray,
            scaleFactor = 1.1,
            minNeighbors = 20,
            minSize = (50,50)
        )
        
        # Draw Rectangle around detected eye
        for (ex,ey,ew,eh) in eye:
            cv2.rectangle(roi_color,(ex,ey),(ex+ew, ey+eh),(255,0,0),2)
    
    # Output
    cv2.imshow("Face with eye Detection System", frame)
    
    # Press 'q' to stop taking feed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
# Release the video feed
web.release()
cv2.destroyAllWindows()
            
            
        
