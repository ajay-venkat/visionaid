import React, { useState, useEffect, useRef } from 'react';
import { StyleSheet, Text, View, TouchableOpacity, Alert } from 'react-native';
import { Camera } from 'expo-camera';
import * as Speech from 'expo-speech';
import * as Haptics from 'expo-haptics';
import * as Location from 'expo-location';
import { Accelerometer } from 'expo-sensors';
import { Audio } from 'expo-av';

const BACKEND_URL = 'http://192.168.1.100:8000'; // Replace with Railway URL

export default function App() {
  const [hasPermission, setHasPermission] = useState(null);
  const [isRecording, setIsRecording] = useState(false);
  const cameraRef = useRef(null);

  useEffect(() => {
    (async () => {
      const { status: cameraStatus } = await Camera.requestCameraPermissionsAsync();
      const { status: locationStatus } = await Location.requestForegroundPermissionsAsync();
      const { status: audioStatus } = await Audio.requestPermissionsAsync();
      setHasPermission(cameraStatus === 'granted' && locationStatus === 'granted' && audioStatus === 'granted');
    })();

    Accelerometer.setUpdateInterval(500);
    const subscription = Accelerometer.addListener(data => {
      const magnitude = Math.sqrt(data.x ** 2 + data.y ** 2 + data.z ** 2);
      if (magnitude > 2.5) triggerSOS();
    });

    return () => subscription.remove();
  }, []);

  const triggerSOS = async () => {
    Alert.alert("SOS Triggered", "Emergency alert will be sent in 3 seconds.", [
      { text: "Cancel", style: "cancel" },
      { text: "Send Now", onPress: () => sendSOS() }
    ]);
  };

  const sendSOS = async () => {
    try {
      Speech.speak("Emergency alert sent to your contacts");
      Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Heavy);
      // Perform API Call to /emergency-alert
    } catch(err) {
      Speech.speak("Unable to send alert, please call emergency services");
    }
  };

  const analyzeFrame = async () => {
    if (!cameraRef.current) return;
    const photo = await cameraRef.current.takePictureAsync({ base64: true, quality: 0.5 });
    // Process backend analysis here: fetch(BACKEND_URL + '/analyze-frame', ...)
    // ...
  };

  useEffect(() => {
    const interval = setInterval(() => {
        // analyzeFrame(); // Uncomment to analyze
    }, 500);
    return () => clearInterval(interval);
  }, []);

  if (hasPermission === null) return <View />;
  if (hasPermission === false) return <Text>No access to needed permissions.</Text>;

  return (
    <View style={styles.container}>
      <Camera style={styles.camera} type={Camera.Constants.Type.back} ref={cameraRef}>
        <View style={styles.buttonContainer}>
          <TouchableOpacity
            style={styles.micButton}
            onPress={() => console.log('Voice command logic')}
          >
            <Text style={{color: 'white', fontSize: 24}}>Voice</Text>
          </TouchableOpacity>
        </View>
      </Camera>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  camera: { flex: 1, justifyContent: 'flex-end', alignItems: 'center' },
  buttonContainer: { marginBottom: 50 },
  micButton: { backgroundColor: 'red', padding: 30, borderRadius: 50 }
});