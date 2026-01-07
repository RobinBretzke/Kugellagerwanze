import json
import threading
import numpy as np
import pyaudio
import calculateFrequencies as cf
from scipy.fftpack import fft
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget, QLabel, QComboBox, QHBoxLayout, QPushButton, QLineEdit, QSpacerItem
from PyQt5.QtCore import QTimer, Qt

class LivePlotWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Live Plot")
        self.setGeometry(100, 100, 1000, 800)

        #Default werte für Plot
        self.Ylimit_sensor1 = 0.1
        self.Ylimit_sensor2 = 0.1
        self.Xlimit = 500

        # Audio-Setup
        self.CHUNK = 1024 * 16              # Samples pro Frame
        self.FORMAT = pyaudio.paInt16       # Audioformat (Bytes pro Sample?)
        self.CHANNELS = 1                   # Einzelkanal für Mikrofon
        self.RATE = 48000 * 1               # Samples pro Sekunde
        self.AMPLITUDE_LIMIT = 10000        # Signalbereich ist -32k bis 32k, begrenze Amplitude auf +/- 4k
        self.device_1 = None
        self.device_2 = None
        self.p = pyaudio.PyAudio()

        # Plot-Setup
        self.fig = Figure(figsize=(15, 7))
        self.canvas = FigureCanvas(self.fig)
        self.ax1 = self.fig.add_subplot(221)
        self.ax2 = self.fig.add_subplot(223)
        self.ax3 = self.fig.add_subplot(222)
        self.ax4 = self.fig.add_subplot(224)

        self.x = np.arange(0, 2 * self.CHUNK, 2)                # Samples (Wellenform)
        self.xf = np.linspace(0, self.RATE, self.CHUNK)         # Frequenzen (Spektrum)

        #Plot Sensor 1
        self.line, = self.ax1.plot(self.x, np.random.rand(self.CHUNK), '-', lw=2)
        self.line_2, = self.ax3.plot(self.x, np.random.rand(self.CHUNK), '-', lw=2)
        self.line_fft, = self.ax2.plot(self.xf, np.random.rand(self.CHUNK), '-', lw=2)
        self.line_2_fft, = self.ax4.plot(self.xf, np.random.rand(self.CHUNK), '-', lw=2)
        self.ax1.set_title('AUDIO WAVEFORM SENSOR 1')
        self.ax1.set_ylabel('volume')
        self.ax1.set_ylim(-self.AMPLITUDE_LIMIT, self.AMPLITUDE_LIMIT)
        self.ax1.set_xlim(0, 2 * self.CHUNK)

        self.ax2.set_xlim(0, self.Xlimit)
        self.ax2.set_ylim(0, self.Ylimit_sensor1)
        self.ax2.set_title('Spectrum SENSOR 1')
        self.ax2.set_ylabel('Amplitude')
        self.ax2.set_xlabel('Frequency [Hz]')
        self.ax2.grid(True)
        self.BPFI1 = self.ax2.axvline(500, label='Innenring', color='red')
        self.BPFO1 = self.ax2.axvline(100, label='Außenring', color='green')
        self.FTF1 = self.ax2.axvline(200, label='Käfig', color='black')
        self.HARMONIC=self.ax2.axvline(60, label='Drehfrequenz',color='blue')

        #Plot Sensor 2
        self.ax3.set_title('AUDIO WAVEFORM SENSOR 2')
        self.ax3.set_ylabel('volume')
        self.ax3.set_ylim(-self.AMPLITUDE_LIMIT, self.AMPLITUDE_LIMIT)
        self.ax3.set_xlim(0, 2 * self.CHUNK)

        self.ax4.set_xlim(0, self.Xlimit)
        self.ax4.set_ylim(0, self.Ylimit_sensor2)
        self.ax4.set_title('Spectrum SENSOR 2')
        self.ax4.set_ylabel('Amplitude')
        self.ax4.set_xlabel('Frequency [Hz]')
        self.ax4.grid(True)

        self.BPFI2 = self.ax4.axvline(50, label='Innenring', color='red')
        self.BPFO2 = self.ax4.axvline(100, label='Außenring', color='green')
        self.FTF2 = self.ax4.axvline(200, label='Käfig', color='black')
        self.HARMONIC2=self.ax4.axvline(60, label='Drehfrequenz',color='blue')
        self.ax4.legend(loc='upper right')
        
        #Gui Setup
        layout = QVBoxLayout()
        # HBoxLayout für die ComboBoxen
        hbox_layout = QHBoxLayout()

        # combobox für Lagerauswahl
        self.bearing_widget = QWidget()
        self.bearing_layout = QVBoxLayout()
        self.bearing_layout.setSpacing(2)
        self.bearing_layout.setContentsMargins(0, 0, 0, 0)
        self.bearing_widget.setLayout(self.bearing_layout)
        self.bearing_label = QLabel("Kugellager auswählen:")
        self.bearing_layout.addWidget(self.bearing_label)
        self.bearing_combobox = QComboBox()
        self.bearing_combobox.setMaximumWidth(250)
        self.bearing_combobox.addItems(self.getBearings())
        self.bearing_combobox.setCurrentIndex(1)
        self.setBearingParam(1)
        self.bearing_combobox.activated.connect(self.setBearingParam)
        self.bearing_layout.addWidget(self.bearing_combobox)

        #Drehzahleingabe
        self.rpm_input = QLineEdit()
        self.rpm_input.setPlaceholderText('Drehzahl')
        self.rpm_input.setMaximumWidth(250)
        
        self.bearing_layout.addWidget(self.rpm_input)
        hbox_layout.addWidget(self.bearing_widget)

        # Combobox für 1. Soundkarte
        self.device_1_widget = QWidget()
        self.device_1_layout = QVBoxLayout()
        self.device_1_layout.setSpacing(0)
        self.device_1_layout.setContentsMargins(0, 0, 0, 0)
        self.device_1_widget.setLayout(self.device_1_layout)
        self.device_1_label = QLabel("Quelle für Sensor 1 wählen:")
        self.device_1_layout.addWidget(self.device_1_label)
        self.device_1_combobox = QComboBox()
        self.device_1_combobox.setMaximumWidth(250)
        self.device_1_combobox.addItems(self.getDevice())
        self.device_1_combobox.activated.connect(self.setDevice)
        self.device_1_layout.addWidget(self.device_1_combobox)

        #Plot Anhalten
        self.stop_button = QPushButton("Plot anhalten")
        self.stop_button.setCheckable(True)#
        self.stop_button.setMaximumWidth(250)
        self.stop_button.setMaximumHeight(30)
        self.stop_button.clicked.connect(self.togglePlot)
        self.device_1_layout.addWidget(self.stop_button)
        hbox_layout.addWidget(self.device_1_widget)

        # Combobox für 2. Soundkarte
        self.device_2_widget = QWidget()
        self.device_2_layout = QVBoxLayout()
        self.device_2_layout.setSpacing(2)
        self.device_2_layout.setContentsMargins(0, 0, 0, 0)
        self.device_2_widget.setLayout(self.device_2_layout)
        self.device_2_label = QLabel("Quelle für Sensor 2 wählen:")
        self.device_2_layout.addWidget(self.device_2_label)
        self.device_2_combobox = QComboBox()
        self.device_2_combobox.setMaximumWidth(250)
        self.device_2_combobox.addItems(self.getDevice())
        self.device_2_combobox.activated.connect(self.setDevice_2)
        self.device_2_layout.addWidget(self.device_2_combobox)
        self.vSpacer=QSpacerItem(2,30)
        self.device_2_layout.addItem(self.vSpacer)
        sensor2_layout = QHBoxLayout()
        sensor2_layout.addWidget(self.device_2_widget)

        #Layout für Achsenskalierung
        text_fields_layout = QVBoxLayout()

        # Textfeld für X-Achsen-Skalierung hinzufügen
        self.XScale = QLineEdit()
        self.XScale.setMaximumWidth(250)
        self.XScale.setMinimumWidth(250)
        self.XScale.setPlaceholderText("X Achsen skalierung")
        self.XScale.returnPressed.connect(self.setXScale)
        text_fields_layout.addWidget(self.XScale)

        #textfelder für Y-Achsen Skalierung
        self.YScale1 = QLineEdit()
        self.YScale1.setMaximumWidth(250)
        self.YScale1.setMinimumWidth(250)
        self.YScale1.setPlaceholderText("Y Achsen Skalierung links")
        self.YScale1.returnPressed.connect(self.setYScale1)
        text_fields_layout.addWidget(self.YScale1)

        self.YScale2 = QLineEdit()
        self.YScale2.setMaximumWidth(250)
        self.YScale2.setMinimumWidth(250)
        self.YScale2.setPlaceholderText("Y Achsen Skalierung rechts")
        self.YScale2.returnPressed.connect(self.setYScale2)
        text_fields_layout.addWidget(self.YScale2)
        sensor2_layout.addLayout(text_fields_layout)
        hbox_layout.addLayout(sensor2_layout)

        # Füge hbox_layout zum Hauptlayout hinzu
        layout.addLayout(hbox_layout)
        
        layout.addWidget(self.canvas)
        self.central_widget = QWidget()
        self.central_widget.setLayout(layout)
        self.setCentralWidget(self.central_widget)
    
    # Sucht verfügbare Audiogeräte und liefert einen Array mit auswählbaren Audiogeräten welche größer gleich einen Eingangskanal haben
    def getDevice(self):
        deviceArray = []
        for i in range(self.p.get_device_count()):
            deviceInfo = self.p.get_device_info_by_index(i)
            if deviceInfo.get('maxInputChannels') >= 1 and deviceInfo.get('hostApi') == 0:
                deviceArray.append(self.p.get_device_info_by_index(i).get('name'))
        return deviceArray
    
    def setXScale(self):
        try:
            self.ax2.set_xlim(0, int(self.XScale.text()))
            self.ax4.set_xlim(0,int(self.XScale.text()))
        except ValueError:
            pass

    def setYScale1(self):
        try:
            self.ax2.set_ylim(0,float(self.YScale1.text()))
        except ValueError:
            pass

    def setYScale2(self):
        try:
            self.ax4.set_ylim(0,float(self.YScale2.text()))
        except ValueError:
            pass

    # Läd die eingespeicherten Lager aus der JSON Datei und liefert einen Array mit den Normbezeichnungen zurück um die Combobox zu befüllen
    def getBearings(self):
        bearingArray = []
        with open('config.json', 'r', encoding='utf-8') as f:
            config = json.load(f)
            for bearing in config['Lager']:  
                bearingArray.append(bearing['Norm']) 
        return bearingArray

    #Wird bei auswahl der Combobox 'device_1' ausgeführt. Stream 1 und plot 1 werden gestartet
    def setDevice(self, index):
        selectedIndex = self.device_1_combobox.currentIndex()
        self.device_1 = selectedIndex
        self.startStream()
        self.startPlot()

    #Wird bei auswahl der Combobox 'device_2' ausgeführt. Stream 2 und plot 2 werden gestartet
    def setDevice_2(self, index):
        selectedIndex = self.device_2_combobox.currentIndex()
        self.device_2 = selectedIndex
        self.startStream_2()
        self.startPlot_2()

    #Wird bei auswahl der Combobox 'Bearing' ausgeführt. Liefert eine Liste mit den relevanten Parametern des Lagers zurück.
    #[0]=D (pitch diameter), [1]=d (ball diameter), [2]=n (number of balls), [3]=theta (contact angle)
    def setBearingParam(self, index):
        selectedIndex = self.bearing_combobox.currentIndex()
        global bearingParam
        bearingParam = []
        with open('config.json', 'r', encoding='utf-8') as f:
            config = json.load(f)
            try:
                bearing = config["Lager"][selectedIndex]
                bearingParam = [bearing['D'], bearing['d'], bearing['n '], bearing['theta']]
            except (KeyError, IndexError) as e:
                print(f"Error loading bearing parameters: {e}")
        
    def startStream(self):
        if hasattr(self, 'stream'):
            self.stopPlot()
            self.stream.stop_stream()
            self.stream.close()

        self.stream = self.p.open(
            format=self.FORMAT,
            channels=self.CHANNELS,
            rate=self.RATE,
            input=True,
            output=False,
            input_device_index=self.device_1,
            frames_per_buffer=self.CHUNK
        )

    def startStream_2(self):
        if hasattr(self, 'stream_2'):
            self.stopPlot_2()
            self.stream_2.stop_stream()
            self.stream_2.close()

        self.stream_2 = self.p.open(
            format=self.FORMAT,
            channels=self.CHANNELS,
            rate=self.RATE,
            input=True,
            output=False,
            input_device_index=self.device_2,
            frames_per_buffer=self.CHUNK
        )

    def startPlot(self):
        if not hasattr(self, 'timer'):
            self.timer = QTimer()
            self.timer.timeout.connect(self.update_plot)
        self.timer.start(100)

    def startPlot_2(self):
        if not hasattr(self, 'timer_2'):
            self.timer_2 = QTimer()
            self.timer_2.timeout.connect(self.update_plot_2)
        self.timer_2.start(100)

    def stopPlot(self):
        if hasattr(self, 'timer'):
            self.timer.stop()

    def stopPlot_2(self):
        if hasattr(self, 'timer_2'):
            self.timer_2.stop()

    # Wird ausgeführt bei klicken auf stop_button. Plot wird angehalten bzw fortgesetzt
    def togglePlot(self):
        if self.stop_button.isChecked():
            self.stopPlot()
            self.stopPlot_2()             
        elif not self.stop_button.isChecked() and (hasattr(self, 'stream') or hasattr(self, 'stream_2')):
            if hasattr(self, 'stream'):
                self.startPlot()
            if hasattr(self, 'stream_2'):
                self.startPlot_2()

    def update_plot(self):
        data = self.stream.read(self.CHUNK, exception_on_overflow=False)
        data_np = np.frombuffer(data, dtype='h')
        self.line.set_ydata(data_np)
        data_np = np.multiply(data_np, np.hamming(self.CHUNK))
        yf = fft(data_np)
        fftYdata = np.abs(yf[0:self.CHUNK]) / (512 * self.CHUNK)
        self.line_fft.set_ydata(fftYdata)
        
        
        try:
            self.BPFI1.set_xdata(cf.BPFI(bearingParam, int(self.rpm_input.text())))
            self.FTF1.set_xdata(cf.FTF(bearingParam, int(self.rpm_input.text())))
            self.BPFO1.set_xdata(cf.BPFO(bearingParam, int(self.rpm_input.text())))
            self.HARMONIC.set_xdata(cf.HARMONIC(int(self.rpm_input.text())))
        except :
            pass
        self.canvas.draw()
        
    def update_plot_2(self):
        data_2 = self.stream_2.read(self.CHUNK, exception_on_overflow=False)
        data_np_2 = np.frombuffer(data_2, dtype='h')
        self.line_2.set_ydata(data_np_2)
        yf_2 = fft(data_np_2)
        fftYdata_2 = np.abs(yf_2[0:self.CHUNK]) / (512 * self.CHUNK)
        self.line_2_fft.set_ydata(fftYdata_2)
        
        try:
            self.BPFI2.set_xdata(cf.BPFI(bearingParam, int(self.rpm_input.text())))
            self.FTF2.set_xdata(cf.FTF(bearingParam, int(self.rpm_input.text())))
            self.BPFO2.set_xdata(cf.BPFO(bearingParam, int(self.rpm_input.text())))
            self.HARMONIC2.set_xdata(cf.HARMONIC(int(self.rpm_input.text())))
        except :
            pass
        self.canvas.draw()


    def closeEvent(self, event):
        self.stopAllPlots()
        self.stream.stop_stream()
        self.stream_2.stop_stream()
        self.stream.close()
        self.stream_2.close()
        self.p.terminate()
        event.accept()

if __name__ == '__main__':
    app = QApplication([])
    window = LivePlotWindow()
    window.show()
    app.exec()
