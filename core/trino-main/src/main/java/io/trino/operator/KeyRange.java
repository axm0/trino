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
import io.trino.spi.block.ByteArrayBlock;
import io.trino.spi.block.IntArrayBlock;
import io.trino.spi.block.LongArrayBlock;
import io.trino.spi.block.ShortArrayBlock;
import io.trino.spi.block.ValueBlock;

import static java.lang.Math.max;
import static java.lang.Math.min;
import static java.lang.Math.toIntExact;

/**
 * The integers from {@code first} to {@code last}, both included, or none when {@code first} is the larger.
 */
record KeyRange(long first, long last)
{
    private static final KeyRange EMPTY = new KeyRange(Long.MAX_VALUE, Long.MIN_VALUE);
    private static final KeyRange LONGS = new KeyRange(Long.MIN_VALUE, Long.MAX_VALUE);
    private static final KeyRange INTS = new KeyRange(Integer.MIN_VALUE, Integer.MAX_VALUE);
    private static final KeyRange SHORTS = new KeyRange(Short.MIN_VALUE, Short.MAX_VALUE);
    private static final KeyRange BYTES = new KeyRange(Byte.MIN_VALUE, Byte.MAX_VALUE);

    public static KeyRange empty()
    {
        return EMPTY;
    }

    /**
     * The smallest range with all keys at the positions from {@code offset} on.
     */
    public static KeyRange ofKeys(ValueBlock block, int offset)
    {
        Bitmap validity = block.getValidityBitmap().orElse(null);
        long first = EMPTY.first;
        long last = EMPTY.last;
        for (int position = offset; position < block.getPositionCount(); position++) {
            if (validity == null || validity.isSet(position)) {
                long key = getKey(block, position);
                first = min(first, key);
                last = max(last, key);
            }
        }
        return new KeyRange(first, last);
    }

    /**
     * Returns the key at a position that is not null.
     */
    public static long getKey(ValueBlock block, int position)
    {
        return switch (block) {
            case LongArrayBlock longs -> longs.getLong(position);
            case IntArrayBlock ints -> ints.getInt(position);
            case ShortArrayBlock shorts -> shorts.getShort(position);
            case ByteArrayBlock bytes -> bytes.getByte(position);
            default -> throw new IllegalArgumentException("Unexpected block: " + block.getClass().getName());
        };
    }

    public boolean isEmpty()
    {
        return first > last;
    }

    public boolean isLargerThan(int size)
    {
        // the distance is unsigned, because it can be more than the largest long
        return !isEmpty() && Long.compareUnsigned(last - first, size) >= 0;
    }

    public int size()
    {
        return isEmpty() ? 0 : toIntExact(last - first + 1);
    }

    public boolean contains(KeyRange other)
    {
        return first <= other.first && other.last <= last;
    }

    public KeyRange union(KeyRange other)
    {
        return new KeyRange(min(first, other.first), max(last, other.last));
    }

    /**
     * Adds unused keys until the range has {@code newSize} keys, so that keys which move a little with every page do not outgrow
     * it each time. They go to the side on which the range has outgrown {@code previous}, or if it has not, to the side on which
     * {@code previous} has more keys to spare. The range gets fewer keys when it reaches the end of the values that {@code block}
     * can hold.
     */
    public KeyRange expand(int newSize, KeyRange previous, ValueBlock block)
    {
        KeyRange possibleKeys = switch (block) {
            case LongArrayBlock _ -> LONGS;
            case IntArrayBlock _ -> INTS;
            case ShortArrayBlock _ -> SHORTS;
            case ByteArrayBlock _ -> BYTES;
            default -> throw new IllegalArgumentException("Unexpected block: " + block.getClass().getName());
        };
        long unusedKeys = newSize - size();
        boolean isOutgrownBelow = first < previous.first;
        boolean isOutgrownAbove = last > previous.last;
        boolean hasMoreToSpareBelow = first - previous.first > previous.last - last;
        if (!isOutgrownAbove && (isOutgrownBelow || hasMoreToSpareBelow)) {
            return new KeyRange(first - minUnsigned(unusedKeys, first - possibleKeys.first), last);
        }
        return new KeyRange(first, last + minUnsigned(unusedKeys, possibleKeys.last - last));
    }

    private static long minUnsigned(long left, long right)
    {
        return Long.compareUnsigned(left, right) < 0 ? left : right;
    }
}
