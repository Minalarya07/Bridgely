import { useCallback, useEffect, useState } from 'react'

export type DevicePermission =
  | 'checking'
  | 'granted'
  | 'denied'
  | 'unavailable'
  | 'unsupported'

type Snapshot = {
  camera: DevicePermission
  microphone: DevicePermission
}

/**
 * Ask the browser for camera and microphone access, then release the devices.
 * The combined request lets the browser show a single permission dialog when
 * it supports that; if it fails we probe each device so we can report which
 * one was blocked or missing.
 */
async function probe(kind: 'video' | 'audio'): Promise<DevicePermission> {
  try {
    const stream = await navigator.mediaDevices.getUserMedia(
      kind === 'video' ? { video: true } : { audio: true },
    )
    stream.getTracks().forEach((track) => track.stop())
    return 'granted'
  } catch (error) {
    if (error instanceof DOMException && error.name === 'NotFoundError') {
      return 'unavailable'
    }
    return 'denied'
  }
}

/**
 * Share one in-flight request between mounts (React StrictMode mounts effects
 * twice in development) so the user is not prompted twice.
 */
let pending: Promise<Snapshot> | null = null

function takeSnapshot(): Promise<Snapshot> {
  if (!pending) {
    pending = (async (): Promise<Snapshot> => {
      if (!navigator.mediaDevices?.getUserMedia) {
        return { camera: 'unsupported', microphone: 'unsupported' }
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: true,
          audio: true,
        })
        stream.getTracks().forEach((track) => track.stop())
        return { camera: 'granted', microphone: 'granted' }
      } catch {
        const [camera, microphone] = await Promise.all([
          probe('video'),
          probe('audio'),
        ])
        return { camera, microphone }
      }
    })().finally(() => {
      pending = null
    })
  }

  return pending
}

export function useDevicePermissions() {
  const [camera, setCamera] = useState<DevicePermission>('checking')
  const [microphone, setMicrophone] = useState<DevicePermission>('checking')

  const request = useCallback(async () => {
    setCamera('checking')
    setMicrophone('checking')
    const snapshot = await takeSnapshot()
    setCamera(snapshot.camera)
    setMicrophone(snapshot.microphone)
  }, [])

  useEffect(() => {
    void request()
  }, [request])

  return { camera, microphone, request }
}
