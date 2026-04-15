import tensorflow as tf
import numpy as np
from PIL import Image,ImageDraw
import tkinter as tk
import matplotlib.pyplot as plt

#LOAD TRAINED MODEL
model=tf.keras.models.load_model('digit_model.h5')

canvas_width=280
canvas_height=280
image=Image.new('L',(canvas_width,canvas_height),'black')
draw=ImageDraw.Draw(image)

def paint(event):
    r=12
    x,y=event.x,event.y
    canvas.create_oval(x-r,y-r,x+r,y+r,fill='white',outline='white')
    draw.ellipse([x-r,y-r,x+r,y+r],fill='white')

def save():
    image.save('digit.png')
    root.destroy()
root=tk.Tk()
root.title('Draw a digit')
canvas=tk.Canvas(root,width=canvas_width,height=canvas_height,bg='black',highlightthickness=0)

canvas.pack()
canvas.bind('<B1-Motion>',paint)

tk.Button(root,text='Save',command=save).pack()
root.mainloop()

#preprocess the image
img=Image.open('digit.png').resize((28,28))
img=np.array(img)/255.0
img=img.reshape(1,28,28)

#predict
prediction=model.predict(img)
digit=np.argmax(prediction)

#show the result
plt.imshow(img[0],cmap='grey')
plt.title(f'predicted digit:{digit}',fontsize=16)
plt.axis('off')
plt.show()



