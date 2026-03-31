from tkinter import *
from tkinter import messagebox
from keras.models import load_model
import matplotlib.pyplot as plt
import cv2
import numpy as np
import os
import pandas


model = load_model('f1.h5')


def get_filenames():
    global path
    path = r"test"
    return os.listdir(path)

def curselect(event):
    global spath
    t1 = event.widget
    #t1 = Listbox(window, height=20, width=60, selectmode=SINGLE, font=("Arial", 15), justify=CENTER)
    index = int(t1.curselection()[0]) #
    spath = t1.get(index)         #
    return spath

def autoroi(img):

    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    thresh = cv2.threshold(gray_img, 130, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.dilate(thresh, None, iterations=5)

    contours, hierarchy = cv2.findContours(
        thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    #key = cv2.contourArea
    biggest = max(contours, key = cv2.contourArea)
    x, y, w, h = cv2.boundingRect(biggest)
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
    roi = img[y:y+h, x:x+w]

    return roi


def prediction():

    img = cv2.imread('test/%s' % (spath))
    img = autoroi(img)
    img = cv2.resize(img, (256, 256))
    img = np.reshape(img, [1, 256, 256, 3])

    prob = model.predict(img)
    Class = prob.argmax(axis=-1)

    return(Class)

def run():

    Class = prediction()
    if (Class == 0):
        messagebox.showinfo('Prediction', 'Glaucoma detected!!')
    else:
        messagebox.showinfo('Prediction', 'Healthy Eye!!')

def run_all():

    x = os.listdir(path)
    y = []
    affected = 0

    for i in x:
        img = cv2.imread('test/%s' % (i))
        img = autoroi(img)
        img = cv2.resize(img, (256, 256))
        img = np.reshape(img, [1, 256, 256, 3])

        prob = model.predict(img)
        Class = prob.argmax(axis=-1)
        y.append(Class[0])
        if Class == 1:
            affected += 1

    df = pandas.DataFrame(data=y, index=x, columns=["output"])
    df.to_csv('output.csv', sep=',')

def ROI():
    img = cv2.imread('test/%s' % (spath))
    roi = autoroi(img)
    cv2.imshow("Region of Interest", roi)


def preview():
    img = cv2.imread('test/%s' % (spath))
    cv2.imshow('Original Image', img)

def greyscale():
    img = cv2.imread('test/%s' % (spath))
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cv2.imshow('Grey Scale Image', grey)

window = Tk()
window.title("Glaucoma Detection")
window.geometry('1000x650')
window.configure(background='white')

l1 = Label(window, text='Glaucomatous Images', font=("Times", 25, "bold"), padx=20, bg='white')
l1.grid(row=0, column=0)

b1 = Button(window, text='Preview', font=("Arial", 15), command=preview)
b1.grid(row=1, column=3, rowspan=1, padx=5)

b2 = Button(window, text='ROI', font=("Arial", 15), command=ROI)
b2.grid(row=3, column=3, rowspan=1, padx=5)

b3 = Button(window, text='Run',font=("Arial", 15), command=run)
b3.grid(row=2, column=5, rowspan=1, padx=5)

b4 = Button(window, text='Run all images', font=("Arial", 15), command=run_all)
b4.grid(row=3, column=5, rowspan=1, padx=5)

b5 = Button(window, text='Grey Scale', font=("Arial", 15), command=greyscale)
b5.grid(row=2, column=3, rowspan=1, padx=5)


t1 = Listbox(window, height=25, width=60, selectmode=SINGLE, font=("Times", 12), justify=CENTER)

t1.grid(row=1, column=0, rowspan=3, padx=10)
for filename in get_filenames():
    t1.insert(END, filename)
t1.bind('<<ListboxSelect>>', curselect)

sb1 = Scrollbar(window)
sb1.grid(row=1, column=1, rowspan=4)

t1.configure(yscrollcommand=sb1.set)
sb1.configure(command=t1.yview)

window.mainloop()
