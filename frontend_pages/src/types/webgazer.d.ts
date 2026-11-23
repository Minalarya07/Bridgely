declare module 'webgazer' {
  export interface WebGazerPrediction {
    x: number
    y: number
    eyeFeatures?: unknown
  }

  export interface WebGazer {
    begin: (onFail?: () => void) => Promise<WebGazer>
    end: () => WebGazer
    pause: () => WebGazer
    resume: () => Promise<WebGazer>
    isReady: () => boolean
    setGazeListener: (listener: (data: WebGazerPrediction | null, elapsedTime: number) => void) => WebGazer
    clearGazeListener: () => WebGazer
    recordScreenPosition: (x: number, y: number, eventType?: string) => WebGazer
    saveDataAcrossSessions: (val: boolean) => WebGazer
    showVideoPreview: (val: boolean) => WebGazer
    showVideo: (val: boolean) => WebGazer
    showFaceOverlay: (val: boolean) => WebGazer
    showFaceFeedbackBox: (val: boolean) => WebGazer
    showPredictionPoints: (val: boolean) => WebGazer
    showGazeDot: (val: boolean) => WebGazer
    applyKalmanFilter: (val: boolean) => WebGazer
    setVideoViewerSize: (w: number, h: number) => WebGazer
    setCameraConstraints: (constraints: MediaTrackConstraints) => Promise<void>
    stopVideo: () => WebGazer
    params: {
      videoContainerId: string
      videoElementId: string
      faceOverlayId: string
      faceFeedbackBoxId: string
      gazeDotId: string
      videoViewerWidth: number
      videoViewerHeight: number
      showVideo: boolean
      showFaceOverlay: boolean
      showFaceFeedbackBox: boolean
      showGazeDot: boolean
      showVideoPreview: boolean
      saveDataAcrossSessions: boolean
      applyKalmanFilter: boolean
      camConstraints: MediaTrackConstraints
      faceFeedbackBoxRatio: number
      mirrorVideo: boolean
      storingPoints: boolean
      moveTickSize: number
    }
  }

  const webgazer: WebGazer
  export default webgazer
}