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
package io.trino.parquet.reader.flat;

import org.junit.jupiter.api.Test;

import java.lang.reflect.Array;
import java.util.List;
import java.util.Random;
import java.util.stream.IntStream;

import static io.trino.parquet.reader.flat.BinaryColumnAdapter.BINARY_ADAPTER;
import static io.trino.parquet.reader.flat.BitColumnAdapter.BIT_ADAPTER;
import static io.trino.parquet.reader.flat.ByteColumnAdapter.BYTE_ADAPTER;
import static io.trino.parquet.reader.flat.Fixed12ColumnAdapter.FIXED12_ADAPTER;
import static io.trino.parquet.reader.flat.Int128ColumnAdapter.INT128_ADAPTER;
import static io.trino.parquet.reader.flat.IntColumnAdapter.INT_ADAPTER;
import static io.trino.parquet.reader.flat.LongColumnAdapter.LONG_ADAPTER;
import static io.trino.parquet.reader.flat.ShortColumnAdapter.SHORT_ADAPTER;
import static io.trino.spi.block.Bitmap.allocateWords;
import static io.trino.spi.block.Bitmap.isSet;
import static io.trino.spi.block.Bitmap.set;
import static org.assertj.core.api.Assertions.assertThat;

final class TestColumnAdapter
{
    private static final int DESTINATION_OFFSET = 3;
    // Eight validity words with up to three transitions, two with scattered nulls, and a partial word
    private static final int MAX_POSITION_COUNT = 10 * Long.SIZE + 17;
    // Positions after the batch, which must not be written
    private static final int DESTINATION_PADDING = 5;

    @Test
    void testUnpackNullValues()
    {
        for (ColumnAdapter<?> adapter : List.of(BYTE_ADAPTER, SHORT_ADAPTER, INT_ADAPTER, LONG_ADAPTER, INT128_ADAPTER, FIXED12_ADAPTER)) {
            assertUnpackNullValues(adapter);
        }
    }

    private static <T> void assertUnpackNullValues(ColumnAdapter<T> adapter)
    {
        long[] valueIsValid = createValidity();
        // Every length, so the packed values end at every place in every kind of word
        for (int positionCount = 1; positionCount <= MAX_POSITION_COUNT; positionCount++) {
            int nonNullCount = countNonNull(valueIsValid, positionCount);
            T destination = createUnwrittenBuffer(adapter, positionCount);
            T source = adapter.createTemporaryBuffer(0, nonNullCount, destination);
            fillWithDistinctValues(source);

            adapter.unpackNullValues(source, destination, valueIsValid, DESTINATION_OFFSET, nonNullCount, positionCount);

            T expected = createUnwrittenBuffer(adapter, positionCount);
            int sourcePosition = 0;
            for (int position = DESTINATION_OFFSET; position < DESTINATION_OFFSET + positionCount; position++) {
                if (isSet(valueIsValid, 0, position)) {
                    adapter.copyValue(source, sourcePosition, expected, position);
                    sourcePosition++;
                }
                else {
                    // The value at a null position is undefined
                    adapter.copyValue(destination, position, expected, position);
                }
            }
            assertThat(destination)
                    .as("%s with %s positions", adapter.getClass().getSimpleName(), positionCount)
                    .isEqualTo(expected);
        }
    }

    // Every byte changes from one value to the next, so a single wrong byte is visible
    private static void fillWithDistinctValues(Object array)
    {
        switch (array) {
            case byte[] values -> {
                for (int i = 0; i < values.length; i++) {
                    values[i] = (byte) (i * 0x05 + 0x44);
                }
            }
            case short[] values -> {
                for (int i = 0; i < values.length; i++) {
                    values[i] = (short) (i * 0x0305 + 0x3344);
                }
            }
            case int[] values -> {
                for (int i = 0; i < values.length; i++) {
                    values[i] = i * 0x0102_0305 + 0x1122_3344;
                }
            }
            case long[] values -> {
                for (int i = 0; i < values.length; i++) {
                    values[i] = i * 0x0102_0305_0709_0B0DL + 0x1122_3344_5566_7788L;
                }
            }
            default -> throw new IllegalArgumentException("Unsupported array type: " + array.getClass());
        }
    }

    private static <T> T createUnwrittenBuffer(ColumnAdapter<T> adapter, int positionCount)
    {
        T buffer = adapter.createBuffer(DESTINATION_OFFSET + positionCount + DESTINATION_PADDING);
        for (int index = 0; index < Array.getLength(buffer); index++) {
            Array.setByte(buffer, index, (byte) -1);
        }
        return buffer;
    }

    @Test
    void testUnpackBinaryNullValuesWithTrailingNullInFragmentedWord()
    {
        int positionCount = Long.SIZE;
        int nonNullCount = positionCount / 2;
        long[] valueIsValid = alternatingValidity(positionCount);
        BinaryBuffer source = new BinaryBuffer(nonNullCount);
        BinaryBuffer destination = new BinaryBuffer(positionCount);
        for (int index = 0; index <= nonNullCount; index++) {
            source.getOffsets()[index] = index * 10;
        }

        BINARY_ADAPTER.unpackNullValues(source, destination, valueIsValid, 0, nonNullCount, positionCount);

        for (int position = 0; position <= positionCount; position++) {
            assertThat(destination.getOffsets()[position]).isEqualTo((position + 1) / 2 * 10);
        }
    }

    @Test
    void testUnpackBitNullValues()
    {
        int positionCount = 129;
        long[] valueIsValid = alternatingValidity(positionCount);
        int nonNullCount = (positionCount + 1) / 2;
        BitBuffer source = new BitBuffer(nonNullCount);
        BitBuffer destination = new BitBuffer(positionCount);
        for (int position = 0; position < nonNullCount; position += 3) {
            set(source.getValues(), 0, position);
        }

        BIT_ADAPTER.unpackNullValues(source, destination, valueIsValid, 0, nonNullCount, positionCount);

        int sourcePosition = 0;
        for (int position = 0; position < positionCount; position++) {
            boolean expected = false;
            if (isSet(valueIsValid, 0, position)) {
                expected = sourcePosition % 3 == 0;
                sourcePosition++;
            }
            assertThat(isSet(destination.getValues(), 0, position)).isEqualTo(expected);
        }
    }

    private static long[] alternatingValidity(int positionCount)
    {
        long[] valueIsValid = allocateWords(positionCount, false);
        for (int position = 0; position < positionCount; position += 2) {
            set(valueIsValid, 0, position);
        }
        return valueIsValid;
    }

    private static long[] createValidity()
    {
        Random random = new Random(42);
        long[] valueIsValid = allocateWords(DESTINATION_OFFSET + MAX_POSITION_COUNT, false);
        for (int position = 0; position < MAX_POSITION_COUNT; position++) {
            // Words with zero, one, two, and three transitions, each starting once with values and once with nulls, then
            // a word with all combinations of four validity bits, which ends with four values, and random validity
            boolean valid = switch (position / Long.SIZE) {
                case 0 -> true;
                case 1 -> false;
                case 2 -> position % Long.SIZE < 20;
                case 3 -> position % Long.SIZE >= 20;
                case 4 -> position % Long.SIZE / 22 % 2 == 0;
                case 5 -> position % Long.SIZE / 22 % 2 == 1;
                case 6 -> position % Long.SIZE / 16 % 2 == 0;
                case 7 -> position % Long.SIZE / 16 % 2 == 1;
                case 8 -> (0xFEDC_BA98_7654_3210L >>> (position % Long.SIZE) & 1) != 0;
                default -> random.nextBoolean();
            };
            if (valid) {
                set(valueIsValid, 0, DESTINATION_OFFSET + position);
            }
        }
        return valueIsValid;
    }

    private static int countNonNull(long[] valueIsValid, int positionCount)
    {
        return (int) IntStream.range(DESTINATION_OFFSET, DESTINATION_OFFSET + positionCount)
                .filter(position -> isSet(valueIsValid, 0, position))
                .count();
    }
}
