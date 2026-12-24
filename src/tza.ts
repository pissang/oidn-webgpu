// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

export type TensorLayout = 'x' | 'oihw';
export type FloatDataType = 'Float32' | 'Float16';
export type DataType = FloatDataType | 'Int8' | 'UInt8';

const scalarBytes: Record<DataType, number> = { Float32: 4, Float16: 2, Int8: 1, UInt8: 1 };

export class TensorDesc {
  dims: number[] = [];
  paddedDims: number[] = [];
  layout: TensorLayout = 'x';
  dataType: DataType = 'Float32';

  getByteSize(): number {
    let size = scalarBytes[this.dataType];
    for (const dim of this.paddedDims) size *= dim;
    return size;
  }
}

export class HostTensor {
  constructor(public desc: TensorDesc, public data: Uint8Array) {}
}

class TZAReader {
  private view: DataView;
  offset = 0;

  constructor(private input: Uint8Array) {
    this.view = new DataView(input.buffer, input.byteOffset, input.byteLength);
  }

  private advance(size: number) {
    const start = this.offset;
    if (size > this.input.length - start) throw new Error('Truncated TZA table');
    this.offset += size;
    return start;
  }

  u8() { return this.view.getUint8(this.advance(1)); }
  u16() { return this.view.getUint16(this.advance(2), true); }
  u32() { return this.view.getUint32(this.advance(4), true); }

  u64() {
    const low = this.u32();
    const high = this.u32();
    if (high > 0x1fffff) throw new Error('TZA offset or size exceeds the safe integer range');
    return high * 4294967296 + low;
  }

  string(size: number) {
    const start = this.advance(size);
    return new TextDecoder().decode(this.input.subarray(start, this.offset));
  }
}

export function tzaVersion(buffer: ArrayBuffer): number {
  const reader = new TZAReader(new Uint8Array(buffer));
  if (reader.u16() !== 0x41d7) throw new Error('invalid or corrupted weights blob');
  return reader.u8();
}

export function parseTZA(buffer: ArrayBuffer): Map<string, HostTensor> {
  const input = new Uint8Array(buffer);
  const reader = new TZAReader(input);
  if (reader.u16() !== 0x41d7) throw new Error('invalid or corrupted weights blob');
  const version = reader.u8();
  reader.u8();
  if (version !== 2 && version !== 3) throw new Error('unsupported weights blob version');
  const tableOffset = reader.u64();
  if (tableOffset < reader.offset || tableOffset > input.length - 4) {
    throw new Error('Invalid TZA table offset');
  }
  reader.offset = tableOffset;
  const count = reader.u32();
  const tensors = new Map<string, HostTensor>();
  for (let i = 0; i < count; ++i) {
    const name = reader.string(reader.u16());
    if (!name || tensors.has(name)) throw new Error(`Invalid or duplicate TZA tensor name: ${name}`);
    const desc = new TensorDesc();
    const rank = reader.u8();
    for (let axis = 0; axis < rank; ++axis) {
      const dim = reader.u32();
      if (dim === 0 || dim > 0x40000000) throw new Error(`Invalid TZA dimension in ${name}`);
      desc.dims.push(dim);
    }
    desc.paddedDims = [...desc.dims];
    const layout = reader.string(rank);
    if (layout !== 'x' && layout !== 'oihw') throw new Error(`Invalid TZA layout in ${name}`);
    desc.layout = layout;
    const type = reader.u8();
    if (type === 102) desc.dataType = 'Float32';
    else if (type === 104) desc.dataType = 'Float16';
    else if (version === 3 && type === 98) desc.dataType = 'Int8';
    else if (version === 3 && type === 66) desc.dataType = 'UInt8';
    else throw new Error(`Invalid TZA data type in ${name}`);

    if (version === 3 && reader.u8() !== 0) throw new Error(`Unsupported TZA compression in ${name}`);
    const offset = reader.u64();
    const size = desc.getByteSize();
    if (version === 3 && reader.u64() !== size) throw new Error(`Unexpected TZA byte size in ${name}`);
    if (offset < 12 || offset > input.length || size > input.length - offset) {
      throw new Error(`TZA tensor ${name} exceeds the blob range`);
    }
    tensors.set(name, new HostTensor(desc, input.slice(offset, offset + size)));
  }
  return tensors;
}
