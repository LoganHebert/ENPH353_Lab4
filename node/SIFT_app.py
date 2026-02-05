#!/usr/bin/env python3

from PyQt5 import QtCore, QtGui, QtWidgets
from python_qt_binding import loadUi

import cv2
import numpy as np
import sys

class My_App(QtWidgets.QMainWindow):

	def __init__(self):
		super(My_App, self).__init__()
		loadUi("./SIFT_app.ui", self)

		self._cam_id = 0
		self._cam_fps = 20
		self._is_cam_enabled = False
		self._is_template_loaded = False

		self.browse_button.clicked.connect(self.SLOT_browse_button)
		self.toggle_cam_button.clicked.connect(self.SLOT_toggle_camera)

		self._camera_device = cv2.VideoCapture(self._cam_id)
		self._camera_device.set(3, 320)
		self._camera_device.set(4, 240)

		# Timer used to trigger the camera
		self._timer = QtCore.QTimer(self)
		self._timer.timeout.connect(self.SLOT_query_camera)
		self._timer.setInterval(int(1000 / self._cam_fps))

		self._sift = cv2.SIFT_create()  # modern SIFT (no xfeatures2d)

		# FLANN params for SIFT (KD-tree)
		index_params = dict(algorithm=1, trees=5)  # 1 = FLANN_INDEX_KDTREE
		search_params = dict(checks=50)
		self._flann = cv2.FlannBasedMatcher(index_params, search_params)

		self._template_kp = None
		self._template_des = None
		self._template_gray = None
		self._template_shape = None  # (h, w)

	def SLOT_browse_button(self):
		dlg = QtWidgets.QFileDialog()
		dlg.setFileMode(QtWidgets.QFileDialog.ExistingFile)
		if not dlg.exec_():
			return

		self.template_path = dlg.selectedFiles()[0]
		self._template_gray = cv2.imread(self.template_path, cv2.IMREAD_GRAYSCALE)
		if self._template_gray is None:
			print("Failed to load template with OpenCV:", self.template_path)
			self._is_template_loaded = False
			return

		self._template_shape = self._template_gray.shape[:2]
		self._template_kp, self._template_des = self._sift.detectAndCompute(self._template_gray, None)

		if self._template_des is None or len(self._template_kp) < 5:
			print("Template has too few SIFT features; choose a more textured image.")
			self._is_template_loaded = False
			return

		self._is_template_loaded = True
		self.template_label.setPixmap(QtGui.QPixmap(self.template_path))
		print("Loaded template image file: " + self.template_path)

	# Source: stackoverflow.com/questions/34232632/
	def convert_cv_to_pixmap(self, cv_img):
		cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
		height, width, channel = cv_img.shape
		bytesPerLine = channel * width
		q_img = QtGui.QImage(cv_img.data, width, height,
					 bytesPerLine, QtGui.QImage.Format_RGB888)
		return QtGui.QPixmap.fromImage(q_img)

	def SLOT_query_camera(self):
		ret, frame = self._camera_device.read()
		if not ret or frame is None:
			return

		# If no template loaded, just display live camera
		if not self._is_template_loaded or self._template_des is None:
			pixmap = self.convert_cv_to_pixmap(frame)
			self.live_image_label.setPixmap(pixmap)
			return

		frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

		kp2, des2 = self._sift.detectAndCompute(frame_gray, None)
		if des2 is None or len(kp2) < 5:
			pixmap = self.convert_cv_to_pixmap(frame)
			self.live_image_label.setPixmap(pixmap)
			return

		# kNN match (k=2) + Lowe ratio test
		matches = self._flann.knnMatch(self._template_des, des2, k=2)

		good = []
		ratio = 0.75
		for m, n in matches:
			if m.distance < ratio * n.distance:
				good.append(m)

		# Need enough points for homography
		MIN_MATCH_COUNT = 10
		out = frame.copy()

		if len(good) >= MIN_MATCH_COUNT:
			src_pts = np.float32([self._template_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
			dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

			H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

			if H is not None:
				h, w = self._template_shape
				corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
				proj = cv2.perspectiveTransform(corners, H)
				cv2.polylines(out, [np.int32(proj)], True, (0, 255, 0), 2, cv2.LINE_AA)

		pixmap = self.convert_cv_to_pixmap(out)
		self.live_image_label.setPixmap(pixmap)


	def SLOT_toggle_camera(self):
		if self._is_cam_enabled:
			self._timer.stop()
			self._is_cam_enabled = False
			self.toggle_cam_button.setText("&Enable camera")
		else:
			self._timer.start()
			self._is_cam_enabled = True
			self.toggle_cam_button.setText("&Disable camera")

if __name__ == "__main__":
	app = QtWidgets.QApplication(sys.argv)
	myApp = My_App()
	myApp.show()
	sys.exit(app.exec_())


