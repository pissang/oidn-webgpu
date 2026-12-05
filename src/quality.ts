import { OIDN_UNET_LARGE_SPEC, OIDN_UNET_SMALL_SPEC, type ValidatedUNetModel } from './modelSpec.js';

export type Quality = 'high' | 'balanced' | 'fast';

type FastModel = 'small' | 'standard' | 'large';

interface TileRule {
  layer: string;
  minPixels: number;
  maxPixels: number;
}

interface StripRule extends TileRule {
  minBand: number;
  maxBand?: number;
}

interface FastWinogradTable {
  tiles: readonly TileRule[];
  strips: readonly StripRule[];
}

const smallTiles = [
  'enc_conv0', 'enc_conv1', 'enc_conv2', 'enc_conv3', 'enc_conv4', 'enc_conv5a', 'enc_conv5b',
  'dec_conv4b', 'dec_conv3b', 'dec_conv2b', 'dec_conv1b'
];
const smallStrips = [
  'enc_conv0', 'enc_conv5a', 'enc_conv5b', 'dec_conv4b', 'dec_conv3b', 'dec_conv2b'
];
const smallStrips4k = [...smallStrips, 'enc_conv2', 'dec_conv1b'];
// Standard weights with the same topology share the intersection of their layer rules.
const standardTiles = ['enc_conv2', 'enc_conv4', 'enc_conv5a', 'enc_conv5b', 'dec_conv4b', 'dec_conv3b'];
const largeTiles = [
  'enc_conv1a', 'enc_conv1b', 'enc_conv2a', 'enc_conv2b', 'enc_conv3a', 'enc_conv3b',
  'enc_conv4a', 'enc_conv4b', 'enc_conv5a', 'enc_conv5b', 'dec_conv4b', 'dec_conv3b',
  'dec_conv2b', 'dec_conv1b', 'dec_conv1c'
];

const tileRules = (layers: readonly string[], minPixels: number, maxPixels: number) =>
  layers.map((layer) => ({ layer, minPixels, maxPixels }));
const pixels1440 = 2560 * 1440;
const pixels4k = 3840 * 2160;

// A minimum requires a win at that area and at every larger measured area
// for the same execution path. Strip measurements also set a band minimum.
const fastLayers: Record<FastModel, FastWinogradTable> = {
  small: {
    tiles: tileRules(smallTiles, 640 * 368, pixels1440),
    strips: [
      ...tileRules(smallStrips, 1920 * 1088, pixels1440).map((rule) => ({ ...rule, minBand: 256 })),
      { layer: 'enc_conv1', minPixels: pixels1440, maxPixels: pixels1440, minBand: 256 },
      // The 4K execution runs with a much shorter strip. Only that measured geometry is covered.
      ...tileRules(smallStrips4k, pixels4k, pixels4k).map((rule) => ({ ...rule, minBand: 16, maxBand: 16 }))
    ]
  },
  standard: {
    tiles: tileRules(standardTiles, 1280 * 720, pixels1440),
    strips: []
  },
  large: {
    tiles: tileRules(largeTiles, 1280 * 720, pixels1440),
    strips: []
  }
};

export function selectFastWinogradLayers(table: FastWinogradTable, pixels: number, band?: number) {
  const inRange = (rule: TileRule) => pixels >= rule.minPixels && pixels <= rule.maxPixels;
  if (band === undefined) return table.tiles.filter(inRange).map(({ layer }) => layer);
  return table.strips.filter((rule) => inRange(rule) && band >= rule.minBand &&
    (rule.maxBand === undefined || band <= rule.maxBand)).map(({ layer }) => layer);
}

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
