import { useCallback, useEffect, useState } from 'react'

export type DevicePermission =
  | 'checking'
  | 'granted'
  | 'denied'
  | 'prompt'
  | 'unavailable'
  | 'unsupported'

type Snapshot = {
  camera: DevicePermission
  microphone: DevicePermission
}

/**
 * Read the browser's stored permission state without opening a device.
 * Chromium supports "camera"/"microphone" here; other browsers reject it and
 * we report "prompt" so the user can ask explicitly with the Retry button.
 */
async function queryPermission(
  name: 'camera' | 'microphone',
): Promise<DevicePermission | null> {
  try {
    const status = await navigator.permissions.query({
      name,
    } as PermissionDescriptor)
    if (status.state === 'granted') return 'granted'
    if (status.state === 'denied') return 'denied'
    return 'prompt'
  } catch {
    return null
  }
}

async function passiveSnapshot(): Promise<Snapshot> {
  if (!navigator.permissions?.query) {
    return { camera: 'unsupported', microphone: 'unsupported' }
  }
  const [camera, microphone] = await Promise.all([
    queryPermission('camera'),
    queryPermission('microphone'),
  ])
  return {
    camera: camera ?? 'prompt',
    microphone: microphone ?? 'prompt',
  }
}

/**
 * Explicit request: actually open camera and microphone, then release them.
 * Only called from the Retry button, so no page grabs the webcam on load.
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

  // Check stored permissions only: no camera or microphone is opened here.
  useEffect(() => {
    let cancelled = false
    void passiveSnapshot().then((snapshot) => {
      if (cancelled) return
      setCamera(snapshot.camera)
      setMicrophone(snapshot.microphone)
    })
    return () => {
      cancelled = true
    }
  }, [])

  return { camera, microphone, request }
}
