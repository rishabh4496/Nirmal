import { useState } from 'react'
import { pickUpscaleFiles } from '../lib/upscalePicker.ts'
import { queueActions, useQueueStore } from '../stores/queueStore.ts'
import { useStageStore } from '../stores/stageStore.ts'
import { timelineStore } from '../stores/timelineStore.ts'
import { InfoTip, Note, Section, Segmented, SliderField, Toggle } from './controls.tsx'

const REFERENCE_IMAGE = /\.(png|jpe?g|webp)$/i

/** Reads the playhead at click time; the deck never subscribes to it. */
export function lockPlayheadReference(): void {
  queueActions.updateFaceIdentity({
    reference_frame_index: timelineStore.getState().currentFrame,
    reference_face_path: null,
  })
}

export function FaceIdentitySection() {
  const face = useQueueStore((s) => s.faceIdentity)
  const isVideo = useStageStore((s) => s.activeMedia?.mediaKind === 'video')
  const [pickerMessage, setPickerMessage] = useState<string | null>(null)
  const active = face.face_enhancement_enabled || face.face_identity_lock_enabled

  const browse = async () => {
    const result = await pickUpscaleFiles('Choose a reference face image')
    if (result.status === 'cancelled') return
    const path = result.paths[0]
    if (result.status !== 'selected' || !path) {
      setPickerMessage(result.message ?? 'The picker did not return a file.')
    } else if (!REFERENCE_IMAGE.test(path)) {
      setPickerMessage('Reference faces must be PNG, JPEG, or WebP images.')
    } else {
      setPickerMessage(null)
      queueActions.updateFaceIdentity({ reference_face_path: path, reference_frame_index: null })
    }
  }

  return (
    <Section id="face" title="Face Identity & Face Restore" summary={active ? 'On' : 'Off'} defaultOpen={active} info="face.section">
      <Toggle
        label="Restore faces"
        info="face.restore"
        checked={face.face_enhancement_enabled}
        onChange={(checked) => queueActions.updateFaceIdentity({ face_enhancement_enabled: checked })}
      />
      <Segmented
        label="Face restorer"
        info="face.restorer"
        value={face.face_backend}
        options={[
          { value: 'gfpgan', label: 'GFPGAN' },
          { value: 'codeformer', label: 'CodeFormer' },
          { value: 'auto', label: 'Auto' },
        ]}
        onChange={(face_backend) => queueActions.updateFaceIdentity({ face_backend })}
      />
      <Toggle
        label="Lock identity to a reference face"
        info="face.identityLock"
        checked={face.face_identity_lock_enabled}
        onChange={(checked) => queueActions.updateFaceIdentity({ face_identity_lock_enabled: checked })}
      />
      <Toggle
        label="I will use identity models for non-commercial work only"
        info="face.nonCommercial"
        checked={face.allow_non_commercial_identity_models === true}
        onChange={(checked) => queueActions.updateFaceIdentity({ allow_non_commercial_identity_models: checked })}
      />
      <div className="op-row">
        <button type="button" className="op-button" onClick={() => void browse()}>Choose reference image</button>
        <button type="button" className="op-button" disabled={!isVideo} onClick={lockPlayheadReference}>
          Lock playhead frame
        </button>
        <InfoTip info="face.reference" />
      </div>
      <p className="op-reference" data-testid="face-reference">
        {face.reference_face_path
          ? face.reference_face_path
          : face.reference_frame_index != null
            ? `Reference: frame ${face.reference_frame_index}`
            : 'No reference selected'}
      </p>
      {pickerMessage && <Note tone="warning">{pickerMessage}</Note>}
      {face.face_identity_lock_enabled && !face.reference_face_path && face.reference_frame_index == null && (
        <Note tone="warning">Identity lock needs a reference: choose an image above, or lock the playhead frame.</Note>
      )}
      <SliderField
        label="Fidelity"
        info="face.fidelity"
        min={0}
        max={1}
        step={0.05}
        value={face.fidelity}
        onChange={(fidelity) => queueActions.updateFaceIdentity({ fidelity })}
      />
    </Section>
  )
}
