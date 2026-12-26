/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package io.trino.operator;

import io.trino.spi.block.Bitmap;
import io.trino.spi.block.Block;
import io.trino.spi.block.IntArrayBlock;
import io.trino.spi.block.LongArrayBlock;
import io.trino.spi.block.ValueBlock;
import io.trino.spi.type.Type;

import java.util.Arrays;
import java.util.List;

import static io.airlift.slice.SizeOf.instanceSize;
import static io.airlift.slice.SizeOf.sizeOf;
import static it.unimi.dsi.fastutil.HashCommon.nextPowerOfTwo;
import static java.lang.Math.max;
import static java.lang.Math.min;

/**
 * Finds the groups of several integer keys that are each in a small range, without a hash and without a comparison of keys. This
 * is only a shortcut in front of a {@link FlatHash}, which has every group, so it can miss a group, and it can be dropped at any
 * time.
 * <p>
 * The slot of a combination of keys is a number with one digit for each column. The digit is zero for null, and otherwise the
 * distance from the smallest key in the range of the column, plus one.
 */
final class DenseCombinationLookup
{
    private static final int INSTANCE_SIZE = instanceSize(DenseCombinationLookup.class);
    // the group id for every slot but one fits in a char
    private static final int MAX_SLOTS = 65_536;

    // For each column, one less than the smallest key of its range, the number of digits, and the weight of its digit in the slot.
    // The first wraps around when the range starts at the smallest long, and the distance from it to a key then wraps back to the
    // digit.
    private long[] bases;
    private int[] radixes;
    private int[] weights;
    // indexed by the slot, zero when the group of the slot is not known
    private char[] groupIdsPlusOne = new char[0];
    // reusable array for the slot of each position in a batch
    private int[] slots;
    // Positions to look up before the next tryWiden. That takes time in proportion to the slots, so it waits for as many positions.
    private int positionsUntilWiden;

    public DenseCombinationLookup(int columnCount)
    {
        bases = new long[columnCount];
        radixes = new int[columnCount];
        weights = new int[columnCount];
    }

    private DenseCombinationLookup(DenseCombinationLookup other)
    {
        bases = other.bases.clone();
        radixes = other.radixes.clone();
        weights = other.weights.clone();
        groupIdsPlusOne = other.groupIdsPlusOne.clone();
        positionsUntilWiden = other.positionsUntilWiden;
    }

    public static boolean isSupported(List<Type> types)
    {
        return types.size() > 1 && types.stream().allMatch(LongGroupByHash::isSupportedType);
    }

    /**
     * Dictionary and run length encoded blocks have faster paths of their own.
     */
    public static boolean isSupported(Block[] blocks)
    {
        for (Block block : blocks) {
            if (!(block instanceof ValueBlock)) {
                return false;
            }
        }
        return true;
    }

    public DenseCombinationLookup copy()
    {
        return new DenseCombinationLookup(this);
    }

    public long getRetainedSizeInBytes()
    {
        return INSTANCE_SIZE + sizeOf(bases) + sizeOf(radixes) + sizeOf(weights) + sizeOf(groupIdsPlusOne) + sizeOf(slots);
    }

    /**
     * The slot of each position in the batch of the last call to {@link #findSlots}.
     */
    public int[] slots()
    {
        return slots;
    }

    /**
     * The group id plus one for each slot, or zero when it is not known. The caller fills in the groups that it finds elsewhere.
     */
    public char[] groupIdsPlusOne()
    {
        return groupIdsPlusOne;
    }

    /**
     * Computes the slots of a batch. Returns false if a key is outside of the range of its column.
     */
    public boolean findSlots(Block[] blocks, int offset, int length)
    {
        positionsUntilWiden = max(positionsUntilWiden - length, 0);
        if (groupIdsPlusOne.length == 0) {
            return false;
        }
        if (slots == null || slots.length < length) {
            slots = new int[length];
        }
        int[] slots = this.slots;
        for (int column = 0; column < blocks.length; column++) {
            ValueBlock block = (ValueBlock) blocks[column];
            Bitmap validity = block.getValidityBitmap().orElse(null);
            long base = bases[column];
            int radix = radixes[column];
            int weight = weights[column];
            boolean inRange;
            if (validity == null && block instanceof IntArrayBlock ints) {
                int valuesOffset = ints.getRawValuesOffset() + offset;
                if (column == 0) {
                    inRange = setInts(ints.getRawValues(), valuesOffset, length, (int) base, radix, weight, slots);
                }
                else {
                    inRange = addInts(ints.getRawValues(), valuesOffset, length, (int) base, radix, weight, slots);
                }
            }
            else if (validity == null && block instanceof LongArrayBlock longs) {
                inRange = addLongs(longs.getRawValues(), longs.getRawValuesOffset() + offset, length, base, radix, weight, column == 0, slots);
            }
            else {
                inRange = addKeys(block, validity, offset, length, base, radix, weight, column == 0, slots);
            }
            if (!inRange) {
                return false;
            }
        }
        return true;
    }

    // A key is in range when its digit is in [1, radix). The largest unsigned value of digit - 1 tells it for the whole batch, so
    // that the loop has no branch and can use vector instructions. Adding Integer.MIN_VALUE turns the unsigned comparison
    // into a signed one, which max needs.
    private static boolean setInts(int[] values, int valuesOffset, int length, int base, int radix, int weight, int[] slots)
    {
        int largest = Integer.MIN_VALUE;
        for (int i = 0; i < length; i++) {
            int digit = values[valuesOffset + i] - base;
            largest = max(largest, digit - 1 + Integer.MIN_VALUE);
            slots[i] = digit * weight;
        }
        return largest < radix - 1 + Integer.MIN_VALUE;
    }

    private static boolean addInts(int[] values, int valuesOffset, int length, int base, int radix, int weight, int[] slots)
    {
        int largest = Integer.MIN_VALUE;
        for (int i = 0; i < length; i++) {
            int digit = values[valuesOffset + i] - base;
            largest = max(largest, digit - 1 + Integer.MIN_VALUE);
            slots[i] += digit * weight;
        }
        return largest < radix - 1 + Integer.MIN_VALUE;
    }

    private static boolean addLongs(long[] values, int valuesOffset, int length, long base, int radix, int weight, boolean first, int[] slots)
    {
        long highBits = 0;
        int largest = Integer.MIN_VALUE;
        for (int i = 0; i < length; i++) {
            long distance = values[valuesOffset + i] - base;
            highBits |= distance >>> 32;
            int digit = (int) distance;
            largest = max(largest, digit - 1 + Integer.MIN_VALUE);
            slots[i] = (first ? 0 : slots[i]) + digit * weight;
        }
        return highBits == 0 && largest < radix - 1 + Integer.MIN_VALUE;
    }

    private static boolean addKeys(ValueBlock block, Bitmap validity, int offset, int length, long base, int radix, int weight, boolean first, int[] slots)
    {
        for (int i = 0; i < length; i++) {
            int digit = 0;
            if (validity == null || validity.isSet(offset + i)) {
                long distance = KeyRange.getKey(block, offset + i) - base;
                if (Long.compareUnsigned(distance - 1, radix - 1) >= 0) {
                    return false;
                }
                digit = (int) distance;
            }
            slots[i] = (first ? 0 : slots[i]) + digit * weight;
        }
        return true;
    }

    /**
     * Returns whether enough positions were looked up since the last {@link #tryWiden}. Until then, the caller finds the groups of
     * a batch with a key outside of the ranges elsewhere.
     */
    public boolean canWiden()
    {
        return positionsUntilWiden == 0;
    }

    /**
     * Extends the range of each column to its keys at the positions from {@code offset} on. Returns false, and leaves the lookup as
     * it is, if there would be too many combinations.
     */
    public boolean tryWiden(Block[] blocks, int offset)
    {
        int columnCount = blocks.length;
        KeyRange[] ranges = getUsedRanges();
        long slotCount = 1;
        for (int column = 0; column < columnCount; column++) {
            KeyRange range = ranges[column].union(KeyRange.ofKeys((ValueBlock) blocks[column], offset));
            if (range.isLargerThan(MAX_SLOTS)) {
                return false;
            }
            ranges[column] = range;
            slotCount *= range.size() + 1;
            if (slotCount > MAX_SLOTS) {
                return false;
            }
        }

        // Round up to powers of two as far as there is room, first the columns that have outgrown their range, because they are
        // likely to do so again.
        for (boolean roundUpOutgrown : new boolean[] {true, false}) {
            for (int column = 0; column < columnCount; column++) {
                KeyRange currentRange = getRange(column);
                KeyRange range = ranges[column];
                boolean isOutgrown = !currentRange.contains(range);
                if (isOutgrown == roundUpOutgrown && !range.isEmpty()) {
                    int radix = range.size() + 1;
                    long otherSlots = slotCount / radix;
                    int newRadix = (int) min(nextPowerOfTwo(radix), MAX_SLOTS / otherSlots);
                    ranges[column] = range.expand(newRadix - 1, currentRange, (ValueBlock) blocks[column]);
                    slotCount = otherSlots * (ranges[column].size() + 1);
                }
            }
        }
        setRanges(ranges);
        positionsUntilWiden = groupIdsPlusOne.length;
        return true;
    }

    /**
     * Returns the keys of the column that have a digit.
     */
    private KeyRange getRange(int column)
    {
        return radixes[column] <= 1 ? KeyRange.empty() : new KeyRange(bases[column] + 1, bases[column] + radixes[column] - 1);
    }

    /**
     * Returns the range of the keys in each column that are in a combination with a known group.
     */
    private KeyRange[] getUsedRanges()
    {
        int columnCount = bases.length;
        int[] firstDigits = new int[columnCount];
        int[] lastDigits = new int[columnCount];
        Arrays.fill(firstDigits, Integer.MAX_VALUE);
        for (int slot = 0; slot < groupIdsPlusOne.length; slot++) {
            if (groupIdsPlusOne[slot] != 0) {
                for (int column = 0; column < columnCount; column++) {
                    int digit = getDigit(slot, column);
                    if (digit != 0) {
                        firstDigits[column] = min(firstDigits[column], digit);
                        lastDigits[column] = max(lastDigits[column], digit);
                    }
                }
            }
        }

        KeyRange[] ranges = new KeyRange[columnCount];
        for (int column = 0; column < columnCount; column++) {
            if (lastDigits[column] == 0) {
                ranges[column] = KeyRange.empty();
            }
            else {
                ranges[column] = new KeyRange(bases[column] + firstDigits[column], bases[column] + lastDigits[column]);
            }
        }
        return ranges;
    }

    /**
     * Moves the group ids to the slots for new ranges, which have all keys in use.
     */
    private void setRanges(KeyRange[] ranges)
    {
        int columnCount = ranges.length;
        long[] newBases = new long[columnCount];
        int[] newRadixes = new int[columnCount];
        int[] newWeights = new int[columnCount];
        int slotCount = 1;
        for (int column = columnCount - 1; column >= 0; column--) {
            newBases[column] = ranges[column].first() - 1;
            newRadixes[column] = ranges[column].size() + 1;
            newWeights[column] = slotCount;
            slotCount *= newRadixes[column];
        }

        char[] newGroupIdsPlusOne = new char[slotCount];
        for (int slot = 0; slot < groupIdsPlusOne.length; slot++) {
            if (groupIdsPlusOne[slot] != 0) {
                int newSlot = 0;
                for (int column = 0; column < columnCount; column++) {
                    int digit = getDigit(slot, column);
                    if (digit != 0) {
                        newSlot += (int) (bases[column] + digit - newBases[column]) * newWeights[column];
                    }
                }
                newGroupIdsPlusOne[newSlot] = groupIdsPlusOne[slot];
            }
        }
        bases = newBases;
        radixes = newRadixes;
        weights = newWeights;
        groupIdsPlusOne = newGroupIdsPlusOne;
    }

    private int getDigit(int slot, int column)
    {
        return slot / weights[column] % radixes[column];
    }
}
