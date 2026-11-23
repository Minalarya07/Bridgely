import { Navigate, Route, Routes } from 'react-router-dom'
import { AppLayout } from './components/AppLayout'
import { Home } from './pages/Home'
import { SignToText } from './pages/SignToText'
import { TextToSign } from './pages/TextToSign'
import { SpeechToText } from './pages/SpeechToText'
import { GazeKeyboard } from './pages/GazeKeyboard'
import { EyeCalibration, hasEyeCalibration } from './pages/EyeCalibration'

function GazeEntry() {
  return hasEyeCalibration() ? (
    <GazeKeyboard />
  ) : (
    <Navigate to="/gaze/calibrate" replace />
  )
}

export default function App() {
  return (
    <Routes>
      <Route path="gaze/calibrate" element={<EyeCalibration />} />
      <Route element={<AppLayout />}>
        <Route index element={<Home />} />
        <Route path="sign" element={<SignToText />} />
        <Route path="speech" element={<SpeechToText />} />
        <Route path="video" element={<TextToSign />} />
        <Route path="gaze" element={<GazeEntry />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  )
}
