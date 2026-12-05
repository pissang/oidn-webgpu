import { OIDN_UNET_LARGE_SPEC, OIDN_UNET_SMALL_SPEC, type ValidatedUNetModel } from './modelSpec.js';

export type Quality = 'high' | 'balanced' | 'fast';

type FastModel = 'small' | 'standard' | 'large';

const smallAndStandard720 = [
  'enc_conv0', 'enc_conv1', 'enc_conv2', 'enc_conv3', 'enc_conv4', 'enc_conv5a', 'enc_conv5b',
  'dec_conv4b', 'dec_conv3b', 'dec_conv2b', 'dec_conv1b'
];
const small1080Strips = [
  'enc_conv0', 'enc_conv5a', 'enc_conv5b', 'dec_conv4b', 'dec_conv3b', 'dec_conv2b'
];
// Intersect the five Standard weight results at each measured tile size.
const standard1080 = ['enc_conv2', 'enc_conv4', 'enc_conv5a', 'enc_conv5b', 'dec_conv4b', 'dec_conv3b'];
const largeTiles = [
  'enc_conv1a', 'enc_conv1b', 'enc_conv2a', 'enc_conv2b', 'enc_conv3a', 'enc_conv3b',
  'enc_conv4a', 'enc_conv4b', 'enc_conv5a', 'enc_conv5b', 'dec_conv4b', 'dec_conv3b',
  'dec_conv2b', 'dec_conv1b', 'dec_conv1c'
];

// Each key describes the aligned extent presented to a convolution. A strip
// entry also needs the measured band, because job count and packing change.
const fastLayers: Record<FastModel, Readonly<Record<string, readonly string[]>>> = {
  small: {
    '640x368': smallAndStandard720,
    '1280x720': smallAndStandard720,
    '1920x1088': smallAndStandard720,
    '1920x1088/256': small1080Strips
  },
  standard: {
    '1280x720': smallAndStandard720,
    '1920x1088': standard1080
  },
  large: {
    '1280x720': largeTiles,
    '1920x1088': largeTiles
  }
};

export function fastWinogradTable(model: ValidatedUNetModel, vendor: string | undefined) {
  if (vendor?.toLowerCase() !== 'apple') return;
  // With a built-in topology, the channel widths also determine the input
  // widths of the convolutions. Custom channel signatures have no timings.
  const channels = [...model.convChannels.values()].map(({ outputChannels }) => outputChannels).join(',');
  if (model.spec === OIDN_UNET_LARGE_SPEC && model.inputChannels === 9 &&
      channels === '64,64,96,96,128,128,192,192,256,256,192,192,128,128,96,96,64,64,3') return fastLayers.large;
  if (model.spec !== OIDN_UNET_SMALL_SPEC) return;
  if (model.inputChannels === 9 && channels === '32,32,32,32,32,32,32,64,64,64,64,64,32,32,32,3') return fastLayers.small;
  if ((model.inputChannels === 3 || model.inputChannels === 9) &&
      channels === '32,32,48,64,80,96,96,112,112,96,96,64,64,64,32,3') return fastLayers.standard;
}
